//! Undo only the changes the handoff still owns. The old subtree may no
//! longer exist or have the same children when a transition ends.
use bevy::{
    ecs::{component::Mutable, entity::EntityHashMap},
    prelude::*,
};

pub(super) struct Claims<T>(EntityHashMap<Claim<T>>);

struct Claim<T> {
    original: Option<T>,
    applied: T,
    active: bool,
}

impl<T> Default for Claims<T> {
    fn default() -> Self {
        Self(EntityHashMap::default())
    }
}

impl<T: Component<Mutability = Mutable> + PartialEq + Clone> Claims<T> {
    pub(super) fn apply(
        &mut self,
        entity: Entity,
        current: Option<Mut<T>>,
        value: T,
        commands: &mut Commands,
    ) {
        // A mesh that changes owners this frame keeps its original snapshot.
        // Release only after all the new claims have been made.
        if current.as_deref() == Some(&value) {
            // Ordinary visible roots don't need an entry. Keep a prior
            // override alive without rewriting a component or cloning it.
            if let Some(claim) = self.0.get_mut(&entity) {
                claim.active = true;
                claim.applied = value;
            }
            return;
        }
        let claim = self.0.entry(entity).or_insert_with(|| Claim {
            original: current.as_deref().cloned(),
            applied: value.clone(),
            active: true,
        });
        claim.active = true;
        claim.applied = value.clone();
        if let Some(mut slot) = current {
            *slot = value;
        } else {
            commands.entity(entity).insert(value);
        }
    }

    pub(super) fn release(&mut self, slots: &mut Query<&mut T>, commands: &mut Commands) {
        self.0.retain(|&entity, claim| {
            if std::mem::take(&mut claim.active) {
                return true;
            }
            // A despawn or a subsequent write by the app wins.
            if let Ok(mut slot) = slots.get_mut(entity)
                && *slot == claim.applied
            {
                if let Some(original) = claim.original.take() {
                    slot.set_if_neq(original);
                } else {
                    commands.entity(entity).remove::<T>();
                }
            }
            false
        });
    }
}

use super::*;

type Instances<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static LodModel,
        &'static GlobalTransform,
        &'static InheritedVisibility,
        Option<&'static LodFarMember>,
        Option<&'static LodModelMaterials>,
        Option<&'static LodMovement>,
    ),
>;

/// Finds entities where any component in [`Instances`] is new or different, or that were disabled.
/// Naming [`Disabled`] here also makes the query look at disabled entities.
type Changes<'w, 's> = Query<
    'w,
    's,
    Entity,
    (
        With<LodModel>,
        Or<(
            Changed<LodModel>,
            Changed<GlobalTransform>,
            Changed<InheritedVisibility>,
            Changed<LodFarMember>,
            Changed<LodModelMaterials>,
            Changed<LodMovement>,
            Added<Disabled>,
        )>,
    ),
>;

/// Finds entities that lost any of these components, were enabled again, or are gone.
type Losses<'w, 's> = (
    RemovedComponents<'w, 's, LodModel>,
    RemovedComponents<'w, 's, GlobalTransform>,
    RemovedComponents<'w, 's, InheritedVisibility>,
    RemovedComponents<'w, 's, LodFarMember>,
    RemovedComponents<'w, 's, LodModelMaterials>,
    RemovedComponents<'w, 's, LodMovement>,
    RemovedComponents<'w, 's, Disabled>,
);

type Sources<'w> = (
    Res<'w, Assets<LodModelAsset>>,
    Res<'w, Made>,
    Option<Res<'w, Assets<StandardMaterial>>>,
);

type Settings<'w> = (
    Res<'w, LodModelSettings>,
    Res<'w, LodQuality>,
    Res<'w, LodDrawSettings>,
);

/// Brings the scene up to date. Looks only at entities that changed, unless an asset did.
pub(super) fn extract(
    (mut scene, mut models): (ResMut<Scene>, ResMut<Models>),
    (items, changes, mut losses): (Extract<Instances>, Extract<Changes>, Extract<Losses>),
    groups: Extract<Query<(Entity, &LodFarGroup)>>,
    sources: Extract<Sources>,
    mut choices: Local<Choices>,
    settings: Extract<Settings>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    let (assets, made, materials) = &*sources;
    let (settings, quality, drawing) = &*settings;
    let scene = &mut *scene;
    scene.settings = **settings;
    scene.quality = **quality;
    scene.drawing = **drawing;
    scene.groups.clear();
    scene.groups.extend(groups.iter().map(|(id, g)| (id, *g)));

    // A new asset can take over the ID of an old one. Set the old model aside in that case.
    let Models {
        states, replaced, ..
    } = &mut *models;
    states.retain(|id, (asset, state)| match assets.get(*id) {
        Some(new) if new.is(asset) => true,
        new => {
            if let (Some(_), State::Ready(model)) = (new, state) {
                replaced.push((asset.clone(), model.clone()));
            }
            false
        }
    });

    // An entity can lose a component and get it back in the same frame, so look at it again.
    let (model, place, visible, member, names, movement, disabled) = &mut *losses;
    let mut lost: Vec<_> = model.read().collect();
    lost.extend(place.read());
    lost.extend(visible.read());
    lost.extend(member.read());
    lost.extend(names.read());
    lost.extend(movement.read());
    lost.extend(disabled.read());
    // Assets decide which models and materials an entity gets.
    let mut again: Vec<_> = if assets.is_changed() || made.is_changed() {
        let gone = scene.entities().filter(|&entity| !items.contains(entity));
        items.iter().map(|item| item.0).chain(gone).collect()
    } else {
        changes.iter().collect()
    };
    again.extend(lost);

    for &entity in &again {
        let item = items.get(entity).ok();
        let item = item.map(|own| (own, own.2.to_matrix()));
        let item = item.filter(|(own, world)| own.3.get() && world.inverse().is_finite());
        let Some(((_, item, _, _, member, names, movement), world)) = item else {
            scene.remove(entity);
            continue;
        };
        let id = item.asset.id();
        if let Some(asset) = assets.get(id) {
            models.start(id, asset, &device, &queue);
        }

        // Objects with equal materials share a set.
        let movement = movement.filter(|movement| movement.moves());
        let set = choices.choose(made, id, names);
        let set = set.map(|set| set.moved_by(movement.map(|m| m.shader.clone())));
        let placed = Placed {
            id,
            world,
            shadows: item.cast_shadows,
            error_scale: item.error_scale,
            voxel_scale: item.voxel_scale,
            mode: item.mode,
            seed: item.seed.unwrap_or_else(|| draw::seed(entity.to_bits())),
            custom: item.custom,
            movement: movement.map_or([0.; 2], |m| [m.reach, m.strength]),
            group: member.map(|m| m.0),
        };
        scene.insert(entity, placed, set);
    }
    if !again.is_empty() {
        choices.trim(made);
    }
    let worn = |asset: &LodModelAsset| {
        let mut sets = scene.sets.iter();
        sets.any(|(_, set)| set.asset().is(asset))
    };
    models.replaced.retain(|(asset, _)| worn(asset));
    let mut lacks = vec![None; scene.sets.end()];
    if let Some(materials) = materials {
        for (number, set) in scene.sets.iter() {
            lacks[number] = set.lacks(materials);
        }
    }
    scene.lacks = lacks;
}

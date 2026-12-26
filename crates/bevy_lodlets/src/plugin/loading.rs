use super::*;

impl Models {
    /// Starts one background load per asset.
    pub(super) fn start(
        &mut self,
        id: Id,
        asset: &LodModelAsset,
        device: &RenderDevice,
        queue: &RenderQueue,
    ) {
        if self.states.contains_key(&id) {
            return;
        }
        let (source, shared) = (asset.clone(), self.shared.clone());
        let (device, queue) = (device.wgpu_device().clone(), (**queue).clone());
        let task = AsyncComputeTaskPool::get().spawn(async move {
            let gpu = (&device, &queue);
            let loading = shared.loader.start(&source.0, gpu)?;
            shared.composite.warm(&device);
            Ok(loading)
        });
        self.states
            .insert(id, (asset.clone(), State::Starting(task)));
    }

    /// The model and materials to draw with one of [`Scene::sets`], once both are ready.
    pub(super) fn ready(
        &self,
        number: usize,
        set: &MaterialSet,
    ) -> Option<(&Arc<DrawModel>, &Arc<Looks>)> {
        match self.looks.get(number)? {
            Status::Ready(looks) => Some((self.model(set)?, looks)),
            Status::Waiting | Status::Failed => None,
        }
    }

    /// Finds the models whose materials aren't ready. The value tells whether one failed.
    fn undressed(&self, scene: &Scene) -> HashMap<Id, bool> {
        let mut undressed: HashMap<_, _> = scene.bare().map(|id| (id, false)).collect();
        for (number, set) in scene.sets.iter() {
            let failed = match self.looks.get(number) {
                None | Some(Status::Ready(_)) => continue,
                Some(Status::Waiting) => false,
                Some(Status::Failed) => true,
            };
            *undressed.entry(set.id()).or_default() |= failed;
        }
        undressed
    }
}

impl State {
    /// Polls preparation and upload without waiting. Propagates errors from either stage.
    fn advance(&mut self) -> anyhow::Result<()> {
        if let Self::Starting(task) = self {
            match block_on(future::poll_once(task)).transpose()? {
                None => return Ok(()),
                Some(loading) => *self = Self::Loading(loading),
            }
        }
        if let Self::Loading(loading) = self
            && let Some(model) = loading.advance()?
        {
            *self = Self::Ready(model);
        }
        Ok(())
    }
}

/// Collects GPU reports from earlier frames, then advances model loads, far mesh builds and
/// voxel loads. Loaded voxels only change here, so all cameras in a frame draw the same ones.
pub(super) fn load(
    mut scene: ResMut<Scene>,
    mut models: ResMut<Models>,
    mut stats: ResMut<LodModelStats>,
    views: Query<&ExtractedView, With<ExtractedCamera>>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    let models = &mut *models;
    let mut next = LodModelStats {
        camera_meshlets: stats.camera_meshlets,
        shadow_meshlets: stats.shadow_meshlets,
        hidden_meshlets: stats.hidden_meshlets,
        late_meshlets: stats.late_meshlets,
        camera_voxels: stats.camera_voxels,
        shadow_voxels: stats.shadow_voxels,
        missed: stats.missed,
        ..default()
    };
    let views = views.iter().map(|view| view_id(&view.retained_view_entity));
    let views: HashSet<_> = views.collect();
    models.too_large.retain(|view| views.contains(view));
    for totals in models.renderer.collect(|view| views.contains(&view)) {
        [next.camera_voxels, next.shadow_voxels] = totals.voxels;
        let meshlets = totals.meshlets;
        [next.camera_meshlets, next.shadow_meshlets] = meshlets.drawn;
        next.hidden_meshlets = meshlets.hidden;
        next.late_meshlets = meshlets.late;
        next.missed += meshlets.missed;
    }
    if next.missed > stats.missed {
        tracing::error!("LODlets lost {} meshlets", next.missed - stats.missed);
    }

    let undressed = models.undressed(&scene);
    for (id, (_, state)) in &mut models.states {
        if let Err(error) = state.advance() {
            tracing::error!("a LODlets model can't be drawn: {error:#}");
            *state = State::Failed;
        }
        match (state, undressed.get(id)) {
            (State::Failed, _) | (State::Ready(_), Some(true)) => next.failed += 1,
            (State::Starting(_) | State::Loading(_), _) | (_, Some(false)) => next.loading += 1,
            (State::Ready(_), None) => next.ready += 1,
        }
    }
    let drawn = scene.sets.drawn();
    let drawn = drawn.filter(|(number, set, _)| models.ready(*number, set).is_some());
    next.waiting = scene.len() - drawn.map(|(.., count)| count).sum::<usize>();

    // Update far groups only after checking which members finished loading.
    if let Some(pipelines) = models.shared.loader.pipelines() {
        let mut update = Update {
            settings: scene
                .groups
                .iter()
                .map(|(&group, own)| (group_id(group), own.0))
                .collect(),
            pitch_scale: scene.quality.far.pitch_scale,
            most_bytes: scene.settings.far_bytes,
            ..default()
        };
        for (entity, object) in scene.members() {
            let Some(group) = object.group.map(group_id) else {
                continue;
            };
            match models.states.get(&object.id) {
                Some((_, State::Ready(model))) => {
                    let member = Member {
                        key: (object_id(entity), model.id),
                        world: object.world,
                        seed: object.seed,
                        mode: object.mode,
                    };
                    update.members.push((group, member, model));
                }
                Some((_, State::Starting(_) | State::Loading(_))) => {
                    update.loading.insert(group);
                }
                // Missing or failed assets must not stall the whole group.
                Some((_, State::Failed)) | None => {}
            }
        }
        let gpu = (device.wgpu_device(), &**queue);
        let totals = models.renderer.groups.update(gpu, pipelines, update);
        next.far_ready = totals.ready;
        next.far_waiting = totals.waiting;
        next.far_failed = totals.failed;
        next.far_bytes = totals.bytes;
    }

    let (loader, wants) = (&models.shared.loader, &mut models.renderer.wants);
    next.streaming = loader.update(device.wgpu_device(), wants, &scene.settings.streaming);
    next.voxel_bytes = loader.voxel_bytes();
    next.shadow_cache_bytes = models.renderer.shadow_bytes();
    next.hidden_bytes = models.renderer.hidden_bytes();
    next.list_bytes = models.renderer.list_bytes();
    models.kept.update(&mut scene);
    *stats = next;
}

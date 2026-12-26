//! Shows what is drawn, how much is loaded and which keys to press.
use super::Walk;
use bevy::{
    prelude::*,
    render::{Render, RenderApp},
};
use bevy_lodlets::{LodModelSettings, LodModelStats};
use std::sync::{Arc, Mutex};

const KEYS: &str = "\
Space  Pause     Arrows  Along the trail     Drag, WASD, Q/E  Look and fly     Shift  Faster
R  Trail     O  Overlook     P  Pines     F  Far view     V  Leaves as voxels     1 2 3  Quality
C  Meshlets in orange, voxels in blue, far meshes in pink     H  Hide     Esc  Exit";

/// The latest numbers from the render world, which runs beside the main one.
#[derive(Resource, Clone, Default)]
struct Latest(Arc<Mutex<LodModelStats>>);

#[derive(Component)]
struct Readout;

pub fn install(app: &mut App) {
    let latest = Latest::default();
    app.insert_resource(latest.clone())
        .add_systems(Startup, setup)
        .add_systems(Update, update);
    app.sub_app_mut(RenderApp)
        .insert_resource(latest)
        .add_systems(Render, |stats: Res<LodModelStats>, latest: Res<Latest>| {
            *latest.0.lock().unwrap() = *stats;
        });
}

fn setup(mut commands: Commands) {
    let panel = |top, bottom| {
        (
            Node {
                position_type: PositionType::Absolute,
                left: px(20),
                top,
                bottom,
                padding: UiRect::axes(px(16), px(12)),
                border_radius: BorderRadius::all(px(9)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.04, 0.09, 0.1, 0.9)),
            TextFont::from_font_size(14.),
            TextColor(Color::srgb(0.96, 0.97, 0.91)),
        )
    };
    commands.spawn((panel(px(20), auto()), Text::default(), Readout));
    commands.spawn((panel(auto(), px(20)), Text::new(KEYS)));
}

fn update(
    walk: Res<Walk>,
    latest: Res<Latest>,
    settings: Res<LodModelSettings>,
    mut readout: Single<&mut Text, With<Readout>>,
    mut panels: Query<&mut Visibility, With<Text>>,
) {
    let shown = match walk.show_text {
        true => Visibility::Inherited,
        false => Visibility::Hidden,
    };
    for mut panel in &mut panels {
        panel.set_if_neq(shown);
    }

    let stats = *latest.0.lock().unwrap();
    let mebibytes = |bytes: u64| bytes as f32 / (1 << 20) as f32;
    let place = if walk.survey.is_some() {
        "Far view".into()
    } else if walk.flight.is_some() {
        "Flying".into()
    } else {
        format!("Trail, {:.0}%", 100. * walk.position())
    };
    let text = format!(
        "{place}, {} × {} pixels\n\
         {} meshlets, {} parts as voxels, {} far meshes\n\
         Voxels: {:.0} of {:.0} MiB, {} loading, {} parts coarser than wanted",
        walk.size.x,
        walk.size.y,
        stats.camera_meshlets,
        stats.camera_voxels,
        stats.far_draws,
        mebibytes(stats.voxel_bytes),
        mebibytes(settings.streaming.memory_bytes),
        stats.streaming.jobs,
        stats.streaming.coarse_parts,
    );
    if readout.0 != text {
        readout.0 = text;
    }
}

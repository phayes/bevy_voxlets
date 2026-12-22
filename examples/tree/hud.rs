//! Show completed render-world choices, including any coarser fallback.
use super::*;
use bevy::render::{Render, RenderSystems};
use std::sync::{Arc, Mutex};

#[derive(Resource, Default, Clone)]
struct LastFrame(Arc<Mutex<VoxletStats>>);
#[derive(Component)]
struct Panel;
#[derive(Component)]
struct Share;
#[derive(Component)]
struct Readout;
#[derive(Component)]
struct ModeText;

pub fn install(app: &mut App) {
    let frame = LastFrame::default();
    app.sub_app_mut(RenderApp)
        .insert_resource(frame.clone())
        .add_systems(Render, publish.in_set(RenderSystems::Cleanup));
    app.insert_resource(frame)
        .add_systems(Startup, setup)
        .add_systems(Last, update);
}

fn publish(frame: Res<LastFrame>, stats: Res<VoxletStats>) {
    *frame.0.lock().unwrap() = *stats;
}
fn label(s: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(s),
        TextFont::from_font_size(size),
        TextColor(color),
    )
}

fn setup(mut commands: Commands, rig: Res<Rig>) {
    let bg = Color::srgba(0.044, 0.104, 0.096, 0.91);
    let accent = Color::srgb(0.69, 0.93, 0.57);
    let white = Color::srgb(0.97, 0.98, 0.93);
    let grey = Color::srgb(0.77, 0.84, 0.82);
    let panel = || (Panel, UiTargetCamera(rig.camera), BackgroundColor(bg));
    commands
        .spawn((
            panel(),
            Node {
                position_type: PositionType::Absolute,
                top: px(24),
                left: px(24),
                width: px(306),
                padding: UiRect::all(px(18)),
                flex_direction: FlexDirection::Column,
                row_gap: px(10),
                border_radius: BorderRadius::all(px(12)),
                ..default()
            },
        ))
        .with_children(|p| {
            p.spawn(label("V O X L E T S     /     INSPECT", 12., accent));
            p.spawn(label(rig.specimen.label(), 18., white));
            if rig.whole_tree {
                p.spawn(label("Whole tree", 14., accent));
            }
            p.spawn((ModeText, label("", 14., accent)));
            p.spawn((
                Node {
                    width: percent(100),
                    height: px(5),
                    ..default()
                },
                BackgroundColor(Color::srgb(0.31, 0.43, 0.48)),
            ))
            .with_child((
                Share,
                Node {
                    height: percent(100),
                    width: px(0),
                    ..default()
                },
                BackgroundColor(accent),
            ));
            p.spawn((Readout, label("", 14., white)));
            p.spawn(label("1  Mesh    2  Voxels    3  Auto", 13., grey));
        });
    let wood = if rig.whole_tree { "" } else { "B  Wood     " };
    commands.spawn((panel(),Node{
        position_type:PositionType::Absolute,bottom:px(22),left:px(24),
        padding:UiRect::axes(px(18),px(12)),row_gap:px(5),max_width:percent(95),
        flex_direction:FlexDirection::Column,border_radius:BorderRadius::all(px(10)),..default()
    })).with_children(|p|{
        p.spawn(label("Drag  Orbit     Right drag  Pan     Wheel or W/S  Zoom     Space  Wind     A/D Q/E  Sun",13.,white));
        p.spawn(label(format!("[ ]  Switch     F  Fade   L  Levels   -/+  Cell     {wood}G  Ground     R  Reset     H  Hide"),13.,grey));
    });
}

#[derive(bevy::ecs::system::SystemParam)]
struct Ui<'w, 's> {
    panels: Query<'w, 's, &'static mut Visibility, With<Panel>>,
    share: Single<'w, 's, &'static mut Node, With<Share>>,
    mode: Single<'w, 's, &'static mut Text, With<ModeText>>,
    info: Single<'w, 's, &'static mut Text, (With<Readout>, Without<ModeText>)>,
}
fn update(
    rig: Res<Rig>,
    fields: Query<&VoxletHandoff>,
    frame: Res<LastFrame>,
    timing: Option<Res<measure::Live>>,
    mut ui: Ui,
    mut smoothed: Local<f32>,
) {
    for mut panel in &mut ui.panels {
        panel.set_if_neq(if rig.show_ui {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    if !rig.show_ui {
        return;
    }
    let pair = fields.get(rig.field).unwrap();
    let p = rig.current;
    let stats = *frame.0.lock().unwrap();
    let share = pair.voxel_share() * 100.;
    let camera = pair.projected_pixels().unwrap_or(0.);
    let mode = format!(
        "{:<6}  {:>3.0}% mesh  {:>3.0}% voxels",
        format!("{:?}", p.mode),
        100. - share,
        share
    );
    ui.mode.set_if_neq(Text::new(mode));
    ui.share.width = percent(share);
    let level = |i: Option<usize>| {
        i.and_then(|n| {
            rig.edges
                .get(n)
                .map(|e| format!("L{n}  {:.1} mm", e * 1000.))
        })
        .unwrap_or_else(|| "off".into())
    };
    let policy = if !p.blend {
        "hard"
    } else if stats.blended_views > 0 {
        "mixing"
    } else {
        "soft"
    };
    let wind = if p.wind { "on" } else { "off" };
    let timing = match timing {
        Some(timing) if timing.milliseconds() > 0. => {
            let new = timing.milliseconds();
            *smoothed = if *smoothed == 0. {
                new
            } else {
                0.9 * *smoothed + 0.1 * new
            };
            format!("View GPU       {:.2} ms", *smoothed)
        }
        Some(_) => "View GPU       waiting".into(),
        None => format!("Source faces   {}", rig.triangles),
    };
    let voxel = pair.projected_voxel_pixels().unwrap_or(0.);
    let metric = match p.metric {
        HandoffMetric::Diameter => "diameter",
        HandoffMetric::FinestVoxel => "voxel",
    };
    let text = format!(
        "Diameter       {camera:.0} px
Finest voxel   {voxel:.2} px
Switch         {:.2} px {metric}
Fade width     {:.2} px
LOD limit      {:.2} px
Level change   {policy}

Camera         {}
Shadow         {}
Resident       {:.0} KiB
{timing}

Sun            {:.0} / {:.0} deg
Wind           {wind}",
        p.switch,
        p.fade,
        p.cell,
        level(stats.camera_level),
        level(stats.shadow_level),
        stats.resident_bytes as f32 / 1024.,
        p.sun.rem_euclid(360.),
        p.height
    );
    ui.info.set_if_neq(Text::new(text));
}

//! Count in-frustum bounds, including objects occluded by the terrain.
use super::*;

#[derive(Component)]
struct Panel;
#[derive(Component)]
struct Readout(usize, usize);
#[derive(Component)]
struct Line;
#[derive(Component)]
struct Progress;
#[derive(Component)]
struct Hint(bool);

pub fn ownership(pair: &VoxletHandoff, id: Entity, study: Option<&FarStatus>) -> usize {
    match study.and_then(|s| s.shares.get(&id)) {
        Some(&u16::MAX) => 3,
        Some(&v) if v > 0 => 1,
        _ => column(pair.voxel_share()),
    }
}
const MINT: Color = Color::srgb(0.54, 0.95, 0.79);
const CREAM: Color = Color::srgb(0.96, 0.97, 0.91);
const HONEY: Color = Color::srgb(1., 0.78, 0.39);
const MUTED: Color = Color::srgb(0.73, 0.83, 0.82);

pub fn column(share: f32) -> usize {
    if share == 0. {
        0
    } else if share == 1. {
        2
    } else {
        1
    }
}

fn intersects(clip: Mat4, g: Grid) -> bool {
    let mut outside = 63;
    for x in [g.lower.x, g.upper().x] {
        for y in [g.lower.y, g.upper().y] {
            for z in [g.lower.z, g.upper().z] {
                let p = clip * Vec4::new(x, y, z, 1.);
                outside &= u8::from(p.x < -p.w)
                    | (u8::from(p.x > p.w) << 1)
                    | (u8::from(p.y < -p.w) << 2)
                    | (u8::from(p.y > p.w) << 3)
                    | (u8::from(p.z < 0.) << 4)
                    | (u8::from(p.z > p.w) << 5);
            }
        }
    }
    outside == 0
}

fn label(name: &str, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(name),
        TextFont::from_font_size(size),
        TextColor(color),
    )
}
/// Create the status panels immediately, even after startup. Return an error if setup
/// fails.
pub fn install(app: &mut App) -> Result<()> {
    app.add_systems(Last, (update, hints))
        .world_mut()
        .run_system_cached(setup)
        .map_err(|e| anyhow::anyhow!("status panels: {e}"))
}

fn setup(mut commands: Commands, walk: Res<Walk>, study: Option<Res<FarStatus>>) {
    let columns = if study.is_some() { 4 } else { 3 };
    let panel = || {
        (
            Panel,
            UiTargetCamera(walk.camera),
            BackgroundColor(Color::srgba(0.039, 0.092, 0.099, 0.91)),
        )
    };
    commands
        .spawn((
            panel(),
            Node {
                position_type: PositionType::Absolute,
                left: px(22),
                top: px(22),
                width: px(if columns == 4 { 352 } else { 294 }),
                padding: UiRect::all(px(17)),
                flex_direction: FlexDirection::Column,
                row_gap: px(7),
                border_radius: BorderRadius::all(px(10)),
                ..default()
            },
        ))
        .with_children(|p| {
            let title = format!("V O X L E T S      /      {}", walk.banner);
            p.spawn(label(&title, 12., MINT));
            p.spawn((Line, label("", 15., CREAM)));
            p.spawn((
                Node {
                    width: percent(100),
                    height: px(3),
                    margin: UiRect::vertical(px(3)),
                    ..default()
                },
                BackgroundColor(Color::srgb(0.19, 0.30, 0.29)),
            ))
            .with_child((
                Progress,
                Node {
                    height: percent(100),
                    ..default()
                },
                BackgroundColor(MINT),
            ));
            let colors = [CREAM, HONEY, MINT, Color::srgb(0.60, 0.82, 1.)];
            for r in 0..=Kind::ALL.len() {
                p.spawn(Node {
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|row| {
                    row.spawn((
                        Node {
                            width: px(83),
                            ..default()
                        },
                        label(
                            if r == 0 {
                                "IN VIEW"
                            } else {
                                Kind::ALL[r - 1].name()
                            },
                            if r == 0 { 11. } else { 14. },
                            MUTED,
                        ),
                    ));
                    for (c, color) in colors.into_iter().take(columns).enumerate() {
                        row.spawn(Node {
                            width: px(58),
                            justify_content: JustifyContent::End,
                            ..default()
                        })
                        .with_children(|cell| {
                            if r == 0 {
                                cell.spawn(label(
                                    ["Mesh", "Fade", "Voxels", "Proxy"][c],
                                    12.,
                                    color,
                                ));
                            } else {
                                cell.spawn((Readout(r - 1, c), label("", 14., color)));
                            }
                        });
                    }
                });
            }
        });
    commands
        .spawn((
            panel(),
            Node {
                position_type: PositionType::Absolute,
                left: px(22),
                bottom: px(20),
                border_radius: BorderRadius::all(px(9)),
                padding: UiRect::axes(px(16), px(11)),
                row_gap: px(5),
                flex_direction: FlexDirection::Column,
                max_width: percent(96),
                ..default()
            },
        ))
        .with_children(|p| {
            p.spawn((Hint(false), label("", 13., CREAM)));
            p.spawn((Hint(true), label("", 13., MINT)));
        });
}

fn update(
    (walk, study): (Res<Walk>, Option<Res<FarStatus>>),
    cameras: Query<(&Camera, &GlobalTransform)>,
    objects: Query<(Entity, &Item, &VoxletHandoff, &GlobalTransform)>,
    mut panels: Query<&mut Visibility, With<Panel>>,
    mut entries: Query<(&Readout, &mut Text), Without<Line>>,
    mut title: Single<&mut Text, With<Line>>,
    mut bar: Single<&mut Node, With<Progress>>,
) {
    for mut panel in &mut panels {
        panel.set_if_neq(if walk.show_ui {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    if !walk.show_ui {
        return;
    }
    let Ok((camera, pose)) = cameras.get(walk.camera) else {
        return;
    };
    let clip = camera.clip_from_view() * pose.to_matrix().inverse();
    let study = study.as_deref();
    let mut counts = [[0; 4]; Kind::ALL.len()];
    for (entity, item, pair, gt) in &objects {
        if intersects(clip * gt.to_matrix(), item.grid) {
            counts[item.kind as usize][ownership(pair, entity, study)] += 1;
        }
    }
    let (line, progress) = if let Some(v) = walk.survey {
        let mode = study.map_or("Individual", |s| s.mode);
        let mut label = format!("{mode} / {:.2} px/m / {:.0} deg", v.ppm, v.elevation);
        if let Some(s) = study {
            if s.error.is_some() {
                label.push_str("\nBake failed / see console");
            } else {
                label.push_str(&format!(
                    "\n{:.2} m grid  /  {}x{} texels per face\n{}/{} ready / {} active / {} fading",
                    s.pitch, s.side, s.side, s.ready, s.total, s.active, s.transitioning
                ));
            }
        }
        let progress = study.map_or(v.ppm / 3.5, |s| s.ready as f32 / s.total.max(1) as f32);
        (label, progress)
    } else {
        let location = if walk.flight.is_some() {
            "Flight"
        } else if walk.paused {
            "Paused"
        } else {
            "Trail"
        };
        let mode = if walk.voxels {
            "Voxels".to_owned()
        } else {
            format!("Auto  {:.2}x", walk.factor)
        };
        (format!("{location}   /   {mode}"), walk.u())
    };
    if title.0 != line {
        title.0 = line;
    }
    bar.width = percent(progress * 100.);
    for (Readout(r, c), mut text) in &mut entries {
        let next = counts[*r][*c].to_string();
        if text.0 != next {
            text.0 = next;
        }
    }
}

fn hints(walk: Res<Walk>, study: Option<Res<FarStatus>>, mut hints: Query<(&Hint, &mut Text)>) {
    for (hint, mut text) in &mut hints {
        let message = match (walk.survey.is_some(), hint.0) {
            (true, false) => {
                "Drag  Orbit    Wheel or W/S  Zoom    A/D  Turn    Q/E  Tilt    T  Top    L  Low    G  Closer    F  Reset"
            }
            (true, true) if study.is_some() => {
                "1  Individual    2  Auto    3  Projection    V  Bypass    O  Overlook    R  Trail    H  Hide    Esc  Exit"
            }
            (true, true) => "O  Overlook    P  Pines    R  Trail    H  Hide    Esc  Exit",
            (false, false) => {
                "Space  Pause    Arrows  Scrub    Drag  Look    WASD  Fly    Q/E  Height    Shift  Fast"
            }
            (false, true) => {
                "V  Voxels    [ ]  Handoff    F  Far    O  Overlook    P  Pines    R  Return    H  Hide    Esc  Exit"
            }
        };
        if text.0 != message {
            text.0 = message.into();
        }
    }
}

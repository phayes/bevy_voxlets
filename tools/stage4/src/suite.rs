//! Scripted runs use the same camera and passes as the interactive lab.
use super::*;
use serde_json::{Value, json};
use std::{fs, time::Instant};

pub fn jobs(o: &Options) -> Vec<Options> {
    if !matches!(o.suite.as_str(), "matrix" | "followups") || o.out.is_none() {
        return vec![o.clone()];
    }
    let mut jobs = vec![];
    let mut add = |id: &str, specimen: &str, edge: Option<f64>, trees, mip, suite: &str| {
        let out = o.out.as_ref().unwrap().join(format!("{specimen}-{id}"));
        jobs.push(Options {
            specimen: specimen.into(),
            edge,
            trees,
            mip,
            suite: suite.into(),
            out: Some(out),
            ..o.clone()
        });
    };
    if o.suite == "followups" {
        for name in ["TICO5", "PISY5", "single", "cross", "branch"] {
            if name == "TICO5" || name == "PISY5" {
                add("controls", name, None, 1, 0, "controls");
            }
            add("directional", name, None, 1, 0, "directional");
        }
        return jobs;
    }
    for (name, h, fine) in [("TICO5", 0.1, 0.0513), ("PISY5", 0.05, 0.0308)] {
        add("main", name, Some(h), 1, 0, "full");
        add("grove", name, Some(h), 4, 0, "scale");
        add("dense", name, Some(h), 9, 0, "scale");
        for (id, edge) in [
            ("coarse", h * 2.),
            ("coarsest", h * 4.),
            ("fine", h * 0.5),
            ("match", fine),
        ] {
            add(id, name, Some(edge), 1, 0, "budget");
        }
    }
    for name in ["single", "cross", "branch"] {
        for mip in [0, 3, 6] {
            add(&format!("mip{mip}"), name, None, 1, mip, "cards");
        }
    }
    jobs
}
struct Lab<'a> {
    app: &'a mut App,
    rig: &'a Rig,
    d: &'a RenderDevice,
    q: &'a RenderQueue,
    path: PathBuf,
    frames: Vec<Value>,
    timings: Vec<Value>,
}
impl Lab<'_> {
    fn step(&mut self, f: Frame, read: bool, reset: bool, time: bool) -> Result<()> {
        self.rig
            .configure(self.app.world_mut(), f, reset, read, time);
        self.app.update();
        self.d
            .wgpu_device()
            .poll(wgpu::PollType::wait_indefinitely())?;
        Ok(())
    }
    fn gpu(&self) -> &gpu::Gpu {
        self.app
            .sub_app(bevy::render::RenderApp)
            .world()
            .resource::<gpu::Gpu>()
    }
    fn record(&mut self, label: &str, f: Frame, reset: bool) -> Result<()> {
        self.step(f, true, reset, false)?;
        let bytes = self.gpu().frame(self.d.wgpu_device())?;
        let name = format!("{label}-{}", f.mode);
        fs::write(self.path.join(format!("{name}.bin")), bytes)?;
        self.frames.push(json!({"name":name,"frame":f}));
        Ok(())
    }
    fn bench(&mut self, f: Frame, n: u32) -> Result<()> {
        let mut records = vec![];
        let mut rejected = 0;
        for j in 0..3 {
            self.step(f, false, j == 0, false)?;
        }
        for i in 0..n * 3 {
            let start = Instant::now();
            self.step(
                Frame {
                    seed: i + 5,
                    normal_seed: i + 5,
                    ..f
                },
                false,
                false,
                true,
            )?;
            let wall = start.elapsed().as_secs_f64() * 1000.;
            let gpu = match self
                .gpu()
                .times(self.d.wgpu_device(), self.q, f.mode, f.taa)
            {
                Ok(g) => g,
                Err(err) => {
                    if rejected == 0 {
                        eprintln!("{err}");
                    }
                    rejected += 1;
                    continue;
                }
            };
            records.push(json!({"gpu":gpu,"wall":wall}));
            if records.len() == n as usize {
                break;
            }
        }
        anyhow::ensure!(records.len() == n as usize, "GPU timestamps unavailable");
        self.timings
            .push(json!({"frame":f,"records":records,"invalid":rejected}));
        Ok(())
    }
}
pub fn run(
    app: &mut App,
    rig: &Rig,
    o: &Options,
    meta: Value,
    d: &RenderDevice,
    q: &RenderQueue,
) -> Result<()> {
    let path = o.out.as_ref().unwrap().clone();
    fs::create_dir_all(&path)?;
    fs::write(path.join("meta.json"), meta.to_string())?;
    let mut lab = Lab {
        app,
        rig,
        d,
        q,
        path,
        frames: vec![],
        timings: vec![],
    };
    let extra = matches!(o.suite.as_str(), "controls" | "directional");
    let card = o.suite == "cards" || rig.base.material[0] == 1;
    let full = o.suite == "full";
    let scale = o.suite == "scale";
    let check = o.suite == "check";
    anyhow::ensure!(
        full || scale || card || check || extra || o.suite == "budget",
        "unknown suite"
    );
    let base = Frame::default();
    for _ in 0..5 {
        lab.step(base, false, true, false)?;
    }
    let start = Instant::now();
    for mode in 0..4 {
        let f = Frame { mode, ..base };
        lab.record("front", f, true)?;
        println!("mode {mode} at {:.3}s", start.elapsed().as_secs_f64());
        if !scale {
            lab.record(
                "below",
                Frame {
                    az: 67.,
                    el: -28.,
                    ..f
                },
                true,
            )?;
            lab.record(
                "oblique",
                Frame {
                    az: 40.,
                    el: 35.,
                    ..f
                },
                true,
            )?;
        }
        if extra {
            if mode == 2 {
                lab.record(
                    "blocked",
                    Frame {
                        fade: 0.5,
                        blocked: true,
                        ..f
                    },
                    true,
                )?;
            }
            if mode == 1 || mode == 2 {
                lab.record("hybrid", Frame { lighting: 3, ..f }, true)?;
                lab.record(
                    "hybridback",
                    Frame {
                        lighting: 3,
                        sun: 180.,
                        ..f
                    },
                    true,
                )?;
                if !card {
                    for lighting in [1, 3] {
                        lab.bench(
                            Frame {
                                lighting,
                                taa: true,
                                ..f
                            },
                            o.runs,
                        )?;
                    }
                }
            }
        }
        if full || card || check || extra {
            lab.record(
                "poles",
                Frame {
                    poles: true,
                    lighting: 2,
                    ..f
                },
                true,
            )?;
            lab.record("pbr", Frame { lighting: 2, ..f }, true)?;
            lab.record("half", Frame { fade: 0.5, ..f }, true)?;
        }
        if card {
            lab.record("grazing", Frame { az: 82., ..f }, true)?;
            lab.record("reverse", Frame { az: 180., ..f }, true)?;
            if mode == 0 {
                for normal_map in [0, 1] {
                    lab.record(&format!("map{normal_map}"), Frame { normal_map, ..f }, true)?;
                }
            }
        }
        if full || card || extra {
            for angle in [0, 45, 90, 135, 180] {
                let sun = angle as f32;
                let a = Frame {
                    lighting: 0,
                    sun,
                    ..f
                };
                lab.record(&format!("sun{angle}"), a, true)?;
                if mode != 0 {
                    lab.record(&format!("fixed{angle}"), Frame { normals: 0, ..a }, true)?;
                }
                if mode == 1 {
                    lab.record(&format!("quad{angle}"), Frame { normals: 2, ..a }, true)?;
                }
            }
            lab.record(
                "reflect",
                Frame {
                    sun: 180.,
                    transmission: 0.,
                    lighting: 0,
                    ..f
                },
                true,
            )?;
            lab.record("shadowed", Frame { sun: 180., ..f }, true)?;
            if mode != 0 {
                lab.record(
                    "resample",
                    Frame {
                        normal_seed: 27,
                        ..f
                    },
                    true,
                )?;
                lab.record("reseed", Frame { seed: 27, ..f }, true)?;
            }
        }
        if !extra && !card && (mode != 0 || full || scale || check) {
            for taa in [false, true] {
                if !taa && !full && !check {
                    continue;
                }
                let profile = Frame {
                    taa,
                    lighting: if mode == 1 { 1 } else { 2 },
                    ..f
                };
                let samples = if mode == 0 && o.specimen == "PISY5" && scale {
                    o.runs.min(5)
                } else {
                    o.runs
                };
                lab.bench(profile, samples)?;
            }
        }
        if full || card || check {
            for kind in ["move", "hold", "hard", "fade"] {
                if (check && kind != "move") || (mode == 0 && matches!(kind, "hard" | "fade")) {
                    continue;
                }
                let steps = if check {
                    2
                } else if full && matches!(kind, "move" | "hold") {
                    88
                } else {
                    32
                };
                let mut last = 0.;
                let mut far = false;
                // Align the 8-sample Halton sequence for paired histories.
                lab.app
                    .world_mut()
                    .resource_mut::<bevy::diagnostic::FrameCount>()
                    .0 = 1024;
                for j in 0..steps {
                    let t = (j as f32 / 12.).min(2.);
                    let travel = if kind == "hold" {
                        0.
                    } else {
                        1. - (1. - t).abs()
                    };
                    let distance = 1.47 + 0.54 * travel;
                    let sway = 0.065 * (travel * std::f32::consts::TAU).sin();
                    if distance > 1.83 {
                        far = true;
                    } else if distance < 1.65 {
                        far = false;
                    }
                    let fade = match kind {
                        "hard" => {
                            if far {
                                1.
                            } else {
                                0.
                            }
                        }
                        "fade" => ((distance - 1.55) / 0.38).clamp(0., 1.),
                        _ => 1.,
                    };
                    let current = Frame {
                        az: travel * 6.,
                        el: -8.,
                        distance,
                        sway,
                        last,
                        seed: 17 + j,
                        normal_seed: 97 + j,
                        taa: true,
                        fade,
                        ..f
                    };
                    last = sway;
                    lab.record(&format!("{kind}{j:02}"), current, j == 0)?;
                }
            }
        }
    }
    fs::write(
        lab.path.join("frames.json"),
        serde_json::to_vec(&lab.frames)?,
    )?;
    fs::write(
        lab.path.join("timings.json"),
        serde_json::to_vec(&lab.timings)?,
    )?;
    println!(
        "{} frames, {:.2}s",
        lab.frames.len(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

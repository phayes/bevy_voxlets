//! Protects opaque voxels from random removal to reduce gaps in solid objects.

/// Controls which voxels the baker always keeps when making a model opaque.
/// The baker may drop other voxels at random. This setting has no effect when `solid` is false.
///
/// A share is the fraction of a voxel that surfaces must cover when viewed from one side.
/// For example, 0.5 means at least half. Lower shares keep more voxels, which can close gaps
/// in rocks and trunks but make leaves look too dense.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(from = "Text", into = "Text")
)]
pub enum KeepFilled {
    /// Allows the baker to drop any voxel at random, even one that looks completely covered.
    Off,
    /// Always keeps voxels that meet either minimum coverage. Each share ranges from 0 to 1.
    Shares {
        /// Minimum share for surfaces visible only from the front, like most rocks and trunks.
        /// Defaults to 0.5.
        one_sided: f32,
        /// Minimum share for surfaces visible from both sides, like most leaves. Defaults to 0.9.
        two_sided: f32,
    },
}

impl Default for KeepFilled {
    fn default() -> Self {
        Self::Shares {
            one_sided: 0.5,
            two_sided: 0.9,
        }
    }
}

impl From<f32> for KeepFilled {
    /// Sets both one-sided and two-sided coverage to the same minimum.
    fn from(share: f32) -> Self {
        Self::Shares {
            one_sided: share,
            two_sided: share,
        }
    }
}

impl KeepFilled {
    /// Returns true for `Off` or if both shares are between 0 and 1, inclusive.
    /// The baker rejects invalid shares.
    pub fn is_valid(self) -> bool {
        self == Self::Off || self.limits().iter().all(|x| (0. ..=1.).contains(x))
    }

    /// Returns the one-sided minimum first, then the two-sided minimum.
    /// For `Off`, both are 2 because coverage can never exceed 1.
    pub(super) fn limits(self) -> [f32; 2] {
        match self {
            Self::Off => [2.; 2],
            Self::Shares {
                one_sided,
                two_sided,
            } => [one_sided, two_sided],
        }
    }

    /// Checks whether the voxel meets either minimum coverage along any axis.
    /// `ahead` and `behind` count rays blocked in opposite directions along each axis.
    /// `trials` counts all rays per axis. This must match `fills` in `bake.wesl`.
    pub(super) fn keeps(self, ahead: glam::UVec3, behind: glam::UVec3, trials: u32) -> bool {
        if (ahead + behind).max_element() == 0 {
            return false;
        }

        // An odd number of rays gives one direction an extra ray, so compare both counts on the
        // same scale.
        let [front, back] = [trials.div_ceil(2), (trials / 2).max(1)];
        let (ahead, behind) = ((ahead * back).as_vec3(), (behind * front).as_vec3());
        let total = (front * back) as f32;

        // One-sided surfaces block rays only from the front, so look for a difference between
        // opposite directions. Two-sided surfaces block rays from both sides, so use their average.
        let one = (ahead - behind).abs().max_element();
        let two = (ahead + behind).max_element();
        let [one_sided, two_sided] = self.limits();
        one >= one_sided * total || two >= two_sided * 2. * total
    }
}

/// YAML accepts `off`, one number for both shares, or both `one_sided` and `two_sided`.
/// Each number must be between 0 and 1, inclusive.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(
    untagged,
    expecting = "keep_filled must be off, a number from 0 to 1, or { one_sided: 0.5, two_sided: 0.9 }"
)]
enum Text {
    Word(Word),
    Share(f32),
    Shares(Shares),
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Word {
    Off,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Shares {
    one_sided: f32,
    two_sided: f32,
}

#[cfg(feature = "serde")]
impl From<Text> for KeepFilled {
    fn from(text: Text) -> Self {
        match text {
            Text::Word(Word::Off) => Self::Off,
            Text::Share(share) => share.into(),
            Text::Shares(Shares {
                one_sided,
                two_sided,
            }) => Self::Shares {
                one_sided,
                two_sided,
            },
        }
    }
}

#[cfg(feature = "serde")]
impl From<KeepFilled> for Text {
    fn from(keep: KeepFilled) -> Self {
        match keep {
            KeepFilled::Off => Self::Word(Word::Off),
            KeepFilled::Shares {
                one_sided,
                two_sided,
            } => Self::Shares(Shares {
                one_sided,
                two_sided,
            }),
        }
    }
}

//! Numbers that an app gives to its objects, groups and views. Keep each one the same from
//! frame to frame, and don't share it with anything else of the same kind.

/// One placed model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct ObjectId(pub u64);

/// Models that share a far mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct GroupId(pub u64);

/// A camera, or one shadow map of a camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ViewId(pub [u64; 3]);

/// An object and the model it shows, which has its own number. Changes with either one.
pub(super) type Key = (ObjectId, u64);

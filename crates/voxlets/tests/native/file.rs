//! A file in memory whose reads can go wrong.
use std::{
    future::poll_fn,
    ops::Range,
    sync::{Arc, Mutex},
    task::Poll,
    time::Duration,
};
use voxlets::ranges::{RangeFuture, RangeSource};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Open,
    /// Reads wait until the mode changes.
    Hold,
    /// Reads block their thread until the mode changes, so nothing can cancel them.
    Block,
    Fail,
    /// Reads succeed with one wrong byte.
    Damage,
}

pub struct File {
    pub bytes: Vec<u8>,
    mode: Mutex<Mode>,
    /// Reads so far, and those still in progress.
    reads: Mutex<[usize; 2]>,
}

impl File {
    pub fn new(bytes: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            bytes,
            mode: Mutex::new(Mode::Open),
            reads: Mutex::default(),
        })
    }

    pub fn set(&self, mode: Mode) {
        *self.mode.lock().unwrap() = mode;
    }

    fn mode(&self) -> Mode {
        *self.mode.lock().unwrap()
    }

    /// How many reads have started, and how many of them are still running.
    pub fn reads(&self) -> [usize; 2] {
        *self.reads.lock().unwrap()
    }
}

/// Counts a read as finished when it's dropped.
struct Running<'a>(&'a File);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.reads.lock().unwrap()[1] -= 1;
    }
}

impl RangeSource for File {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
        Box::pin(async move {
            self.reads.lock().unwrap().iter_mut().for_each(|n| *n += 1);
            let _running = Running(self);
            poll_fn(|context| {
                if self.mode() == Mode::Hold {
                    std::thread::sleep(Duration::from_millis(1));
                    context.waker().wake_by_ref();
                    return Poll::Pending;
                }
                Poll::Ready(())
            })
            .await;
            while self.mode() == Mode::Block {
                std::thread::sleep(Duration::from_millis(1));
            }
            if self.mode() == Mode::Fail {
                return Err(std::io::Error::other("the cable is unplugged"));
            }
            let mut bytes = self.bytes[range.start as usize..range.end as usize].to_vec();
            if self.mode() == Mode::Damage {
                bytes[0] ^= 1;
            }
            Ok(bytes)
        })
    }
}

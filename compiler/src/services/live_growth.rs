use std::fmt;

use kintsugi::domain::Shape;

use super::GrowthConfig;
use crate::domain::{EncodedSample, Mutation, Rng, TrainingSession, losses};
use crate::ports::ModelTrainer;

/// Rivals that are raised at a time.
const LITTER: usize = 4;
/// Labels to know before raising rivals, and the fewest new ones to test them on.
const FIRST_TRIAL: usize = 16;
/// New labels after which a rival can take over, once there are plenty.
const TRIAL: usize = 100;
/// New labels after which rivals that are only a little better have to go.
const LONGEST_TRIAL: usize = 400;
/// How many standard errors better a bigger network has to be.
const WORTH_IT: f64 = 1.5;

/// A network in use took another shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Takeover {
    pub from: Shape,
    pub to: Shape,
    pub mutation: Mutation,
}

impl fmt::Display for Takeover {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { from, to, mutation } = self;
        if from == to {
            return write!(f, "still {to}, with {mutation}");
        }
        write!(f, "from {from} to {to}: {mutation}")
    }
}

/// Grows a network while it is in use.
///
/// The network that answers never changes shape itself. Next to it a few rivals learn from the same
/// labels, each with one mutation. Every new label is a test for all of them before it is a lesson.
/// A rival takes over once it has done better on them, so nobody ever gets an answer from a network
/// that hasn't proven itself.
#[derive(Clone, Debug, Default)]
pub struct LiveGrowth {
    rivals: Vec<Rival>,
    /// How the network in use did on the labels of this trial.
    losses: Vec<f32>,
}

#[derive(Clone, Debug)]
struct Rival {
    mutation: Mutation,
    session: TrainingSession,
    losses: Vec<f32>,
}

impl LiveGrowth {
    /// Tests everybody on new labels. Call it before anybody has learned from them.
    pub fn test(&mut self, in_use: &TrainingSession, new: &[EncodedSample]) {
        if self.rivals.is_empty() {
            return;
        }
        self.losses.extend(losses(&in_use.weights, new));
        for rival in &mut self.rivals {
            rival.losses.extend(losses(&rival.session.weights, new));
        }
    }

    /// Lets the rivals learn, and one of them take over if it has earned it.
    ///
    /// `known` are the labels that the network in use keeps learning from.
    pub fn advance<M: ModelTrainer>(
        &mut self,
        in_use: &mut TrainingSession,
        known: &[EncodedSample],
        trainer: &M,
        config: &GrowthConfig,
        rng: &mut Rng,
    ) -> Option<Takeover> {
        // A rival that can't be trained is out.
        (self.rivals).retain_mut(|rival| trainer.step(&mut rival.session, known).is_ok());

        let mut takeover = None;
        // While little is known, any test says a lot.
        let trial = (known.len() / 3).clamp(FIRST_TRIAL, TRIAL);
        if self.losses.len() >= trial {
            if let Some(winner) = self.winner(in_use.weights.shape) {
                let winner = self.rivals.swap_remove(winner);
                takeover = Some(Takeover {
                    from: in_use.weights.shape,
                    to: winner.session.weights.shape,
                    mutation: winner.mutation,
                });
                *in_use = winner.session;
                self.rivals.clear();
            } else if self.losses.len() >= LONGEST_TRIAL || !self.is_open() {
                self.rivals.clear();
            }
        }
        if self.rivals.is_empty() && known.len() >= FIRST_TRIAL {
            self.losses.clear();
            for _ in 0..LITTER {
                let shape = in_use.weights.shape;
                let mutation = Mutation::draw(shape, config.max_width, rng);
                let weights = mutation.apply(&in_use.weights, known, rng);
                let mut session = TrainingSession::new(weights, Rng::seeded(rng.next_u64()));
                let practised = trainer.practise(&mut session, known, config.min_updates);
                if practised.is_ok() {
                    self.rivals.push(Rival {
                        mutation,
                        session,
                        losses: Vec::new(),
                    });
                }
            }
        }
        takeover
    }

    /// The best of those that deserve to take over from a network of this shape. Being bigger has to
    /// pay off measurably. Whoever isn't bigger only has to be as good.
    fn winner(&self, shape: Shape) -> Option<usize> {
        let deserving = self.rivals.iter().enumerate().filter_map(|(i, rival)| {
            let (gain, error) = self.gain(rival);
            let bigger = rival.session.weights.shape.param_count() > shape.param_count();
            (gain >= if bigger { WORTH_IT * error } else { 0.0 }).then_some((i, gain))
        });
        deserving.max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
    }

    /// Whether any rival is ahead.
    fn is_open(&self) -> bool {
        self.rivals.iter().any(|rival| self.gain(rival).0 > 0.0)
    }

    /// How much less a rival loses per label than the network in use, and the standard error of that.
    fn gain(&self, rival: &Rival) -> (f64, f64) {
        let gains = || (self.losses.iter().zip(&rival.losses)).map(|(a, b)| f64::from(a - b));
        let count = self.losses.len() as f64;
        let mean = gains().sum::<f64>() / count;
        let variance = gains()
            .map(|gain| (gain - mean) * (gain - mean))
            .sum::<f64>()
            / count;
        (mean, (variance / count).sqrt())
    }
}

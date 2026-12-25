//! Atoms that attract and repel each other (Lennard-Jones), in a box whose sides wrap around.
//!
//! Everything is in reduced units: the size of an atom, its mass and the depth of the attraction are 1.

pub type Vector = [f64; 3];

const CUTOFF: f64 = 2.5;
const TIME_STEP: f64 = 0.004;

#[derive(Clone, Debug)]
pub struct Atoms {
    pub side: f64,
    pub positions: Vec<Vector>,
    velocities: Vec<Vector>,
    forces: Vec<Vector>,
    random: u64,
}

impl Atoms {
    /// A perfect face-centred cubic crystal of `4 * cells³` atoms.
    pub fn crystal(cells: usize, density: f64, temperature: f64, seed: u64) -> Self {
        let count = 4 * cells.pow(3);
        let side = (count as f64 / density).cbrt();
        let unit = side / cells as f64;
        let mut positions = Vec::with_capacity(count);
        for cell in 0..cells.pow(3) {
            let corner = [cell % cells, cell / cells % cells, cell / cells / cells];
            for offset in [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ] {
                positions.push([0, 1, 2].map(|axis| (corner[axis] as f64 + offset[axis]) * unit));
            }
        }
        let mut atoms = Self {
            side,
            velocities: Vec::new(),
            forces: vec![[0.0; 3]; count],
            positions,
            random: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
        };
        atoms.velocities = (0..count)
            .map(|_| [0; 3].map(|_| (0..12).map(|_| atoms.uniform()).sum::<f64>() - 6.0))
            .collect();
        for axis in 0..3 {
            let drift = atoms.velocities.iter().map(|v| v[axis]).sum::<f64>() / count as f64;
            atoms.velocities.iter_mut().for_each(|v| v[axis] -= drift);
        }
        atoms.set_temperature(temperature);
        atoms.update_forces();
        atoms
    }

    fn uniform(&mut self) -> f64 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        (self.random >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn temperature(&self) -> f64 {
        let sum: f64 = self.velocities.iter().flatten().map(|v| v * v).sum();
        sum / (3 * self.positions.len()) as f64
    }

    fn set_temperature(&mut self, target: f64) {
        let scale = (target / self.temperature()).sqrt();
        self.velocities
            .iter_mut()
            .flatten()
            .for_each(|v| *v *= scale);
    }

    /// Shortest way from one point to another, through the walls if need be.
    fn between(&self, from: Vector, to: Vector) -> Vector {
        [0, 1, 2].map(|axis| {
            let distance = to[axis] - from[axis];
            distance - self.side * (distance / self.side).round()
        })
    }

    fn update_forces(&mut self) {
        let mut forces = std::mem::take(&mut self.forces);
        forces.iter_mut().for_each(|force| *force = [0.0; 3]);
        for a in 0..self.positions.len() {
            for b in a + 1..self.positions.len() {
                let way = self.between(self.positions[a], self.positions[b]);
                let squared = way[0] * way[0] + way[1] * way[1] + way[2] * way[2];
                if squared < CUTOFF * CUTOFF {
                    let inverse = 1.0 / (squared * squared * squared);
                    let strength = 24.0 * inverse * (2.0 * inverse - 1.0) / squared;
                    for axis in 0..3 {
                        forces[a][axis] -= strength * way[axis];
                        forces[b][axis] += strength * way[axis];
                    }
                }
            }
        }
        self.forces = forces;
    }

    /// Moves the atoms on and keeps them at a temperature.
    pub fn run(&mut self, steps: usize, temperature: f64) {
        for step in 0..steps {
            for atom in 0..self.positions.len() {
                for axis in 0..3 {
                    self.velocities[atom][axis] += 0.5 * TIME_STEP * self.forces[atom][axis];
                    self.positions[atom][axis] += TIME_STEP * self.velocities[atom][axis];
                }
            }
            self.update_forces();
            for (velocity, force) in self.velocities.iter_mut().zip(&self.forces) {
                for axis in 0..3 {
                    velocity[axis] += 0.5 * TIME_STEP * force[axis];
                }
            }
            if step % 10 == 0 {
                self.set_temperature(temperature);
            }
        }
    }

    /// How far atoms are from where they were, on average, across the walls of the box.
    pub fn moved_since(&self, before: &Self) -> f64 {
        let squares: f64 = (self.positions.iter().flatten())
            .zip(before.positions.iter().flatten())
            .map(|(now, then)| (now - then) * (now - then))
            .sum();
        (squares / self.positions.len() as f64).sqrt()
    }

    /// The nearest atoms, closest first: distance and direction.
    pub fn nearest(&self, atom: usize, count: usize) -> Vec<(f64, Vector)> {
        let mut others: Vec<_> = (0..self.positions.len())
            .filter(|&other| other != atom)
            .map(|other| {
                let way = self.between(self.positions[atom], self.positions[other]);
                let distance = way.iter().map(|x| x * x).sum::<f64>().sqrt();
                (distance, way.map(|x| x / distance))
            })
            .collect();
        others.select_nth_unstable_by(count, |a, b| a.0.total_cmp(&b.0));
        others.truncate(count);
        others.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        others
    }
}

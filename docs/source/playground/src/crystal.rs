//! 256 atoms in a box, see `examples/melting`. Visitors heat them, and the network says of every
//! atom whether it still belongs to the crystal.

use std::cell::RefCell;

use melting::atoms::Atoms;
use melting::order::{Surroundings, in_crystal};

struct Sample {
    atoms: Atoms,
    /// Two coordinates and a depth from 0 to 1 per atom.
    places: Vec<f32>,
    solid: Vec<u8>,
}

thread_local! {
    static SAMPLE: RefCell<Option<Sample>> = const { RefCell::new(None) };
}

fn with<T>(run: impl FnOnce(&mut Sample) -> T) -> Option<T> {
    SAMPLE.with_borrow_mut(|sample| sample.as_mut().map(run))
}

/// A perfect crystal, as warm as in the example.
#[unsafe(no_mangle)]
pub extern "C" fn crystal_start(seed: u32, temperature: f64) -> usize {
    let atoms = Atoms::crystal(4, 0.95, temperature, seed.into());
    let count = atoms.positions.len();
    SAMPLE.set(Some(Sample {
        atoms,
        places: vec![0.0; 3 * count],
        solid: vec![1; count],
    }));
    count
}

/// Moves the atoms on. The result has three numbers for each: where it is, from 0 to 1, and how far
/// at the back. The box has no walls, atoms that leave on one side come back on the other.
#[unsafe(no_mangle)]
pub extern "C" fn crystal_run(steps: usize, temperature: f64) -> *const f32 {
    with(|sample| {
        sample.atoms.run(steps, temperature);
        let places = sample.places.as_chunks_mut::<3>().0;
        for (place, position) in places.iter_mut().zip(&sample.atoms.positions) {
            *place = position.map(|x| (x / sample.atoms.side).rem_euclid(1.0) as f32);
        }
        sample.places.as_ptr()
    })
    .unwrap_or(std::ptr::null())
}

/// Asks the network about some of the atoms, starting at `from`. All at once would take too long for
/// a moving picture.
#[unsafe(no_mangle)]
pub extern "C" fn crystal_look(from: usize, count: usize) -> *const u8 {
    with(|sample| {
        let all = sample.solid.len();
        for atom in (from..from + count).map(|atom| atom % all) {
            sample.solid[atom] = u8::from(in_crystal(Surroundings::of(&sample.atoms, atom)));
        }
        sample.solid.as_ptr()
    })
    .unwrap_or(std::ptr::null())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_after(steps: usize, temperature: f64) -> usize {
        let count = crystal_start(7, 0.8);
        crystal_run(steps, temperature);
        crystal_look(0, count);
        with(|sample| sample.solid.iter().filter(|solid| **solid == 1).count()).unwrap()
    }

    #[test]
    fn heat_melts_it() {
        assert!(solid_after(400, 0.6) > 200);
        assert!(solid_after(1500, 2.2) < 25);
    }
}

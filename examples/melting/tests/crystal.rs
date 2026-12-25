use melting::atoms::Atoms;
use melting::order::{Surroundings, in_crystal};

#[test]
fn every_atom_of_a_perfect_crystal_belongs_to_it() {
    let atoms = Atoms::crystal(4, 0.95, 0.8, 1);
    assert!((0..atoms.positions.len()).all(|atom| in_crystal(Surroundings::of(&atoms, atom))));
}

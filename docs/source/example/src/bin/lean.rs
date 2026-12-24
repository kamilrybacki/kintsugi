// docs:lean
use compiler::{adapters::*, domain::Task, ports::ArtifactStore};
use triage::is_urgent;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let declared = is_urgent::unfreeze().task();
    let task = Task::new(declared.spec, declared.eval_suite, declared.laws)?;
    let store = FsArtifactStore::new();
    let weights = store.load(&task.spec)?.ok_or("not frozen yet")?;

    let proof = LeanProver::export(&task, &weights)?;
    LeanProver::default().check(&proof)?;

    println!("{}", store.save_proof(&task.spec, &proof)?.display());
    Ok(())
}
// docs:end

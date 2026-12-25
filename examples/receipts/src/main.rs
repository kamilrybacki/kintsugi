//! Reads receipts: `cargo run --release -p receipts -- <file.csv>...`

use receipts::reader::read;
use receipts::scan::Page;

fn main() -> std::process::ExitCode {
    let files: Vec<String> = std::env::args().skip(1).collect();
    if files.is_empty() {
        eprintln!("Usage: receipts <file.csv>...");
        return std::process::ExitCode::from(2);
    }
    for file in files {
        let text = match std::fs::read(&file) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(error) => {
                eprintln!("{file}: {error}");
                return std::process::ExitCode::FAILURE;
            }
        };
        let record = read(&Page::parse(&text));
        println!("{file}");
        println!("  shop     {}", record.shop);
        println!("  address  {}", record.address);
        println!(
            "  date     {}",
            record.date.map_or("?".into(), |date| date.to_string())
        );
        let total = |cents: u32| format!("{}.{:02}", cents / 100, cents % 100);
        println!("  total    {}", record.total.map_or("?".into(), total));
        println!("  {}", if record.check { "please check" } else { "ok" });
    }
    std::process::ExitCode::SUCCESS
}

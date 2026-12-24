use triage::{Ticket, billing, is_urgent, outages};

fn page_someone(ticket: Ticket) {
    println!("Wake someone up: {ticket:?}");
}

fn main() {
    let ticket = outages()[0].input;
    let tickets = outages().into_iter().chain(billing()).map(|c| c.input);
    // docs:ordinary
    if is_urgent(ticket) {
        page_someone(ticket);
    }

    let (now, later): (Vec<_>, Vec<_>) =
        tickets.partition(|&ticket| is_urgent(ticket));
    // docs:end
    println!("{} now, {} later", now.len(), later.len());
}

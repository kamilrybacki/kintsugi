//! What text recognition returns for a page: pieces of text and where they are.

/// A piece of text with its position in pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub text: String,
}

impl Piece {
    pub fn height(&self) -> f32 {
        self.bottom - self.top
    }

    pub fn middle(&self) -> f32 {
        (self.top + self.bottom) / 2.0
    }
}

/// Pieces that stand next to each other, from left to right.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row(pub Vec<Piece>);

impl Row {
    pub fn text(&self) -> String {
        let texts: Vec<_> = self.0.iter().map(|piece| piece.text.as_str()).collect();
        texts.join(" ")
    }
}

/// A receipt from top to bottom.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Page {
    pub rows: Vec<Row>,
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
    /// Height of ordinary text on this page.
    pub text_height: f32,
}

impl Page {
    /// Reads one piece per line: eight coordinates of its corners, then its text, separated by commas.
    /// Lines that don't look like that are skipped.
    pub fn parse(text: &str) -> Self {
        Self::new(text.lines().filter_map(parse_piece).collect())
    }

    pub fn new(mut pieces: Vec<Piece>) -> Self {
        if pieces.is_empty() {
            return Self::default();
        }
        pieces.sort_by(|a, b| a.middle().total_cmp(&b.middle()));
        let least = |value: fn(&Piece) -> f32| pieces.iter().map(value).fold(f32::MAX, f32::min);
        let most = |value: fn(&Piece) -> f32| pieces.iter().map(value).fold(f32::MIN, f32::max);
        let mut heights: Vec<_> = pieces.iter().map(Piece::height).collect();
        heights.sort_by(f32::total_cmp);

        let mut page = Self {
            rows: Vec::new(),
            left: least(|piece| piece.left),
            right: most(|piece| piece.right),
            top: least(|piece| piece.top),
            bottom: most(|piece| piece.bottom),
            text_height: heights[heights.len() / 2].max(1.0),
        };
        for piece in pieces {
            // Receipts are rarely scanned perfectly straight, so rows get some slack.
            match page.rows.last_mut() {
                Some(row) if piece.middle() - row.0[0].middle() < 0.6 * page.text_height => {
                    row.0.push(piece);
                }
                _ => page.rows.push(Row(vec![piece])),
            }
        }
        for row in &mut page.rows {
            row.0.sort_by(|a, b| a.left.total_cmp(&b.left));
        }
        page
    }
}

fn parse_piece(line: &str) -> Option<Piece> {
    let mut parts = line.trim_end().splitn(9, ',');
    let mut corners = [0.0_f32; 8];
    for corner in &mut corners {
        *corner = parts.next()?.trim().parse().ok()?;
    }
    let text = parts.next()?.trim().to_owned();
    let [x0, y0, x1, y1, x2, y2, x3, y3] = corners;
    Some(Piece {
        left: x0.min(x1).min(x2).min(x3),
        right: x0.max(x1).max(x2).max(x3),
        top: y0.min(y1).min(y2).min(y3),
        bottom: y0.max(y1).max(y2).max(y3),
        text,
    })
}

/-!
# A second opinion on nematic functions

Nemalite proves the laws of a network on its own before it freezes the weights. This file lets Lean
repeat that proof without trusting Nemalite: the checker below is proven correct, and Lean's kernel
runs it with exact fractions. Nothing here needs Mathlib.
-/

namespace Nemalite

/-- A 32-bit float, exactly. -/
def float (mantissa : Int) (shift : Nat) : Rat := mkRat mantissa (2 ^ shift)

/-! ## What a network computes -/

inductive Feature where
  | flag
  | range (min max : Rat)
  | real

def clamp (min max v : Rat) : Rat := if v < min then min else if max < v then max else v

def scale (min max v : Rat) : Rat := (clamp min max v - min) / (max - min) * 2 - 1

/-- Turns a value into what the network sees. -/
def Feature.encode : Feature → Rat → Rat
  | .flag, v => if 1 / 2 < v then 1 else 0
  | .range min max, v => scale min max v
  | .real, v => v

def encode : List Feature → List Rat → List Rat
  | f :: fs, v :: vs => f.encode v :: encode fs vs
  | _, _ => []

def relu (z : Rat) : Rat := if 0 < z then z else 0

def dot : List Rat → List Rat → Rat
  | a :: as, x :: xs => a * x + dot as xs
  | _, _ => 0

structure Neuron where
  weights : List Rat
  bias : Rat

/-- Two layers. The slack is how far a neuron may be off the exact result, because the code that
ships rounds to 32 bits. -/
structure Network where
  inputs : List Feature
  hidden : List Neuron
  output : List Neuron
  hiddenSlack : Rat
  outputSlack : Rat

/-- `values` is what a layer may come up with, slack included. -/
def Layer (f : Rat → Rat) (slack : Rat) (x : List Rat) : List Neuron → List Rat → Prop
  | [], [] => True
  | n :: ns, v :: vs =>
    (f (dot n.weights x + n.bias) - slack ≤ v ∧ v ≤ f (dot n.weights x + n.bias) + slack)
      ∧ Layer f slack x ns vs
  | _, _ => False

def Network.Computes (net : Network) (input logits : List Rat) : Prop :=
  ∃ hidden, Layer relu net.hiddenSlack (encode net.inputs input) net.hidden hidden
    ∧ Layer id net.outputSlack hidden net.output logits

/-- A flag is set if its logit is positive. -/
def Reads : List Rat → List Bool → Prop
  | [], [] => True
  | y :: ys, b :: bs => (if b then 0 < y else y < 0) ∧ Reads ys bs
  | _, _ => False

/-- Whatever the rounding does within the slack, the answer for `input` is `expected`. -/
def Network.Answers (net : Network) (input : List Rat) (expected : List Bool) : Prop :=
  ∀ logits, net.Computes input logits → Reads logits expected

/-- The same network without any rounding. -/
def Network.run (net : Network) (input : List Rat) : List Bool :=
  let hidden := net.hidden.map fun n => relu (dot n.weights (encode net.inputs input) + n.bias)
  net.output.map fun n => decide (0 < dot n.weights hidden + n.bias)

/-! ## The inputs a law is about -/

inductive Limit where
  | any
  | on
  | off
  | atLeast (t : Rat)
  | atMost (t : Rat)
  | within (low high : Rat)

def Limit.Holds : Limit → Rat → Prop
  | .any, _ => True
  | .on, v => 1 / 2 < v
  | .off, v => v ≤ 1 / 2
  | .atLeast t, v => t ≤ v
  | .atMost t, v => v ≤ t
  | .within low high, v => low ≤ v ∧ v ≤ high

def Hold : List Limit → List Rat → Prop
  | [], [] => True
  | l :: ls, v :: vs => l.Holds v ∧ Hold ls vs
  | _, _ => False

/-- The values one input of the network can take. -/
inductive Span where
  | flag
  | number (low high : Rat)

def Span.Has : Span → Rat → Prop
  | .flag, x => x = 0 ∨ x = 1
  | .number low high, x => low ≤ x ∧ x ≤ high

def Inside : List Span → List Rat → Prop
  | [], [] => True
  | s :: ss, x :: xs => s.Has x ∧ Inside ss xs
  | _, _ => False

def span : Feature → Limit → Option Span
  | .flag, .any => some .flag
  | .flag, .on => some (.number 1 1)
  | .flag, .off => some (.number 0 0)
  | .range min max, limit =>
    if min < max then
      match limit with
      | .any => some (.number (-1) 1)
      | .atLeast t => some (.number (scale min max t) 1)
      | .atMost t => some (.number (-1) (scale min max t))
      | .within low high => some (.number (scale min max low) (scale min max high))
      | _ => none
    else none
  | .real, .within low high => some (.number low high)
  | _, _ => none

def spans : List Feature → List Limit → Option (List Span)
  | [], [] => some []
  | f :: fs, l :: ls =>
    match span f l, spans fs ls with
    | some s, some ss => some (s :: ss)
    | _, _ => none
  | _, _ => none

/-! ## The checker

On a small enough region every ReLU stays close to a straight line. With lines in their place the
network is linear, and the largest value of something linear is easy to find. Nemalite suggests how
to cut the region up and which lines to use. The checker trusts neither. -/

structure Line where
  slope : Rat
  offset : Rat

inductive Proof where
  | lines (lines : List Line)
  | split (slot : Nat) (at_ : Rat) (below above : Proof)

def Span.low : Span → Rat
  | .flag => 0
  | .number low _ => low

def Span.high : Span → Rat
  | .flag => 1
  | .number _ high => high

def lowest : List Rat → List Span → Rat
  | a :: as, s :: ss => (if 0 ≤ a then a * s.low else a * s.high) + lowest as ss
  | _, _ => 0

def highest : List Rat → List Span → Rat
  | a :: as, s :: ss => (if 0 ≤ a then a * s.high else a * s.low) + highest as ss
  | _, _ => 0

def below : Nat → Rat → List Span → List Span
  | 0, m, .number low _ :: ss => .number low m :: ss
  | 0, _, .flag :: ss => .number 0 0 :: ss
  | n + 1, m, s :: ss => s :: below n m ss
  | _, _, [] => []

def above : Nat → Rat → List Span → List Span
  | 0, m, .number _ high :: ss => .number m high :: ss
  | 0, _, .flag :: ss => .number 1 1 :: ss
  | n + 1, m, s :: ss => s :: above n m ss
  | _, _, [] => []

/-- Whether the line stays above the ReLU between `low` and `high`, or below it if the neuron counts
negatively. -/
def Line.fits (line : Line) (factor low high : Rat) : Bool :=
  decide (0 ≤ line.slope) && decide (line.slope ≤ 1) &&
    if 0 ≤ factor then
      decide (0 ≤ line.slope * low + line.offset) && decide (high ≤ line.slope * high + line.offset)
    else decide (line.offset ≤ 0)

def fit (box : List Span) : List Neuron → List Rat → List Line → Bool
  | [], [], [] => true
  | n :: ns, f :: fs, l :: ls =>
    l.fits f (lowest n.weights box + n.bias) (highest n.weights box + n.bias) && fit box ns fs ls
  | _, _, _ => false

def add : List Rat → List Rat → List Rat
  | a :: as, b :: bs => (a + b) :: add as bs
  | [], bs => bs
  | as, [] => as

/-- The slopes of the linear network. -/
def slopes : List Neuron → List Rat → List Line → List Rat
  | n :: ns, f :: fs, l :: ls => add (n.weights.map (f * l.slope * ·)) (slopes ns fs ls)
  | _, _, _ => []

def size (f : Rat) : Rat := if 0 ≤ f then f else -f

/-- The constant part of the linear network. -/
def constant (slack : Rat) : List Neuron → List Rat → List Line → Rat
  | n :: ns, f :: fs, l :: ls =>
    f * (l.slope * n.bias + l.offset) + size f * slack + constant slack ns fs ls
  | _, _, _ => 0

/-- Checks that `sign` times the logit of `neuron` is negative in the whole box. -/
def Network.keeps (net : Network) (neuron : Neuron) (sign : Rat) : List Span → Proof → Bool
  | box, .lines ls =>
    let factors := neuron.weights.map (sign * ·)
    fit box net.hidden factors ls &&
      decide (highest (slopes net.hidden factors ls) box + constant net.hiddenSlack net.hidden factors ls
        + sign * neuron.bias + net.outputSlack < 0)
  | box, .split slot m p q =>
    net.keeps neuron sign (below slot m box) p && net.keeps neuron sign (above slot m box) q

def Network.keepsAll (net : Network) (box : List Span) :
    List Neuron → List Bool → List Proof → Bool
  | [], [], [] => true
  | n :: ns, b :: bs, p :: ps =>
    net.keeps n (if b then -1 else 1) box p && net.keepsAll box ns bs ps
  | _, _, _ => false

def Network.check (net : Network) (limits : List Limit) (expected : List Bool)
    (proofs : List Proof) : Bool :=
  match spans net.inputs limits with
  | some box => net.keepsAll box net.output expected proofs
  | none => false

/-! ## Why the checker can be trusted -/

theorem mul_le (a : Rat) {x y : Rat} (ha : 0 ≤ a) (h : x ≤ y) : a * x ≤ a * y :=
  Rat.mul_le_mul_of_nonneg_left h ha

theorem mul_ge (a : Rat) {x y : Rat} (ha : a ≤ 0) (h : x ≤ y) : a * y ≤ a * x := by
  have := mul_le (-a) (by grind) h
  grind

theorem Span.bounds {s : Span} {x : Rat} (h : s.Has x) : s.low ≤ x ∧ x ≤ s.high := by
  cases s <;> simp only [Span.Has, Span.low, Span.high] at * <;> grind

theorem dot_bounds : ∀ {a : List Rat} {box : List Span} {x : List Rat}, Inside box x →
    lowest a box ≤ dot a x ∧ dot a x ≤ highest a box
  | [], _, _, _ => by simp [lowest, highest, dot]
  | _ :: _, [], [], _ => by simp [lowest, highest, dot]
  | a :: as, s :: ss, x :: xs, h => by
    have ih := dot_bounds (a := as) h.2
    have hs := Span.bounds h.1
    simp only [lowest, highest, dot]
    split
    · have := mul_le a ‹_› hs.1
      have := mul_le a ‹_› hs.2
      grind
    · have := mul_ge a (by grind) hs.1
      have := mul_ge a (by grind) hs.2
      grind

theorem dot_add : ∀ (a b x : List Rat), dot (add a b) x = dot a x + dot b x
  | [], b, x => by simp only [add, dot]; grind
  | _ :: _, [], x => by simp only [add]; cases x <;> simp only [dot] <;> grind
  | a :: as, b :: bs, [] => by simp only [add, dot]; grind
  | a :: as, b :: bs, x :: xs => by
    have := dot_add as bs xs
    simp only [add, dot]
    grind

theorem dot_map (c : Rat) : ∀ (a x : List Rat), dot (a.map (c * ·)) x = c * dot a x
  | [], x => by simp only [List.map, dot]; grind
  | a :: as, [] => by simp only [List.map, dot]; grind
  | a :: as, x :: xs => by
    have := dot_map c as xs
    simp only [List.map, dot]
    grind

/-- A fitting line is on the right side of the ReLU. -/
theorem Line.sound {l : Line} {f low high z : Rat} (h : l.fits f low high = true)
    (h₁ : low ≤ z) (h₂ : z ≤ high) : f * relu z ≤ f * (l.slope * z + l.offset) := by
  simp only [Line.fits, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨h0, h1⟩, h⟩ := h
  by_cases hf : 0 ≤ f
  · simp only [hf, ite_true, Bool.and_eq_true, decide_eq_true_eq] at h
    apply mul_le f hf
    have a := mul_le l.slope h0 h₁
    have b := mul_le (1 - l.slope) (by grind) h₂
    unfold relu
    split <;> grind
  · simp only [hf, ite_false, decide_eq_true_eq] at h
    apply mul_ge f (by grind)
    unfold relu
    split
    · have := mul_le (1 - l.slope) (x := 0) (y := z) (by grind) (by grind)
      grind
    · have := mul_le l.slope (x := z) (y := 0) h0 (by grind)
      grind

theorem size_sound (f : Rat) {e s : Rat} (h₁ : -s ≤ e) (h₂ : e ≤ s) : f * e ≤ size f * s := by
  unfold size
  split
  · exact mul_le f ‹_› h₂
  · have := mul_ge f (by grind) h₁
    grind

theorem linear_sound {box : List Span} {x : List Rat} {slack : Rat} (hx : Inside box x) :
    ∀ {ns : List Neuron} {fs : List Rat} {ls : List Line} {hidden : List Rat},
      fit box ns fs ls = true → Layer relu slack x ns hidden →
      dot fs hidden ≤ dot (slopes ns fs ls) x + constant slack ns fs ls
  | [], [], [], [], _, _ => by simp only [dot, slopes, constant]; grind
  | n :: ns, f :: fs, l :: ls, v :: vs, h, hv => by
    simp only [fit, Bool.and_eq_true] at h
    have ih := linear_sound hx h.2 hv.2
    have hz := dot_bounds (a := n.weights) hx
    have hl := Line.sound (z := dot n.weights x + n.bias) h.1 (by grind) (by grind)
    have hs := size_sound f (e := v - relu (dot n.weights x + n.bias)) (s := slack)
      (by have := hv.1; grind) (by have := hv.1; grind)
    simp only [dot, slopes, constant, dot_add, dot_map]
    grind

theorem split_sound : ∀ {slot : Nat} {m : Rat} {box : List Span} {x : List Rat}, Inside box x →
    Inside (below slot m box) x ∨ Inside (above slot m box) x
  | _, _, [], [], _ => by simp [below, Inside]
  | 0, m, .number low high :: ss, x :: xs, h => by
    simp only [below, above, Inside, Span.Has] at *
    by_cases x ≤ m <;> grind
  | 0, _, .flag :: ss, x :: xs, h => by
    simp only [below, above, Inside, Span.Has] at *
    grind
  | n + 1, m, s :: ss, x :: xs, h => by
    have := split_sound (slot := n) (m := m) h.2
    simp only [below, above, Inside] at *
    grind

theorem Network.keeps_sound {net : Network} {n : Neuron} {sign y : Rat} {x hidden : List Rat}
    (hh : Layer relu net.hiddenSlack x net.hidden hidden)
    (hs : sign = 1 ∨ sign = -1)
    (hy : dot n.weights hidden + n.bias - net.outputSlack ≤ y
      ∧ y ≤ dot n.weights hidden + n.bias + net.outputSlack) :
    ∀ {p : Proof} {box : List Span}, Inside box x → net.keeps n sign box p = true → sign * y < 0
  | .lines ls, box, hx, h => by
    simp only [Network.keeps, Bool.and_eq_true, decide_eq_true_eq] at h
    have hl := linear_sound hx h.1 hh
    have hb := (dot_bounds (a := slopes net.hidden (n.weights.map (sign * ·)) ls) hx).2
    rw [dot_map] at hl
    have := h.2
    cases hs with
    | inl h1 => subst h1; grind
    | inr h1 => subst h1; grind
  | .split slot m p q, box, hx, h => by
    simp only [Network.keeps, Bool.and_eq_true] at h
    cases split_sound (slot := slot) (m := m) hx with
    | inl hx => exact Network.keeps_sound hh hs hy hx h.1
    | inr hx => exact Network.keeps_sound hh hs hy hx h.2

theorem Network.keepsAll_sound {net : Network} {box : List Span} {x hidden : List Rat}
    (hx : Inside box x) (hh : Layer relu net.hiddenSlack x net.hidden hidden) :
    ∀ {ns : List Neuron} {bs : List Bool} {ps : List Proof} {ys : List Rat},
      net.keepsAll box ns bs ps = true → Layer id net.outputSlack hidden ns ys → Reads ys bs
  | [], [], [], [], _, _ => trivial
  | n :: ns, b :: bs, p :: ps, y :: ys, h, hy => by
    simp only [Network.keepsAll, Bool.and_eq_true] at h
    refine ⟨?_, Network.keepsAll_sound hx hh h.2 hy.2⟩
    have := Network.keeps_sound (sign := if b then -1 else 1) (y := y) hh (by cases b <;> simp)
      (by simpa using hy.1) hx h.1
    cases b <;> simp at * <;> grind

theorem clamp_bounds {min max v : Rat} (h : min < max) :
    min ≤ clamp min max v ∧ clamp min max v ≤ max := by
  unfold clamp
  grind

theorem clamp_mono {min max v w : Rat} (h : min < max) (hv : v ≤ w) :
    clamp min max v ≤ clamp min max w := by
  unfold clamp
  grind

theorem ratio_mono {min max a b : Rat} (h : min < max) (hab : a ≤ b) :
    (a - min) / (max - min) * 2 - 1 ≤ (b - min) / (max - min) * 2 - 1 := by
  have hp : 0 ≤ (max - min)⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr (by grind))
  have := mul_le (max - min)⁻¹ hp (x := a - min) (y := b - min) (by grind)
  simp only [Rat.div_def]
  grind

theorem scale_mono {min max v w : Rat} (h : min < max) (hv : v ≤ w) :
    scale min max v ≤ scale min max w := ratio_mono h (clamp_mono h hv)

theorem scale_bounds {min max v : Rat} (h : min < max) :
    -1 ≤ scale min max v ∧ scale min max v ≤ 1 := by
  have hc := clamp_bounds (v := v) h
  have low := ratio_mono h hc.1
  have high := ratio_mono h hc.2
  have one : (max - min) / (max - min) = 1 := by
    rw [Rat.div_def]; exact Rat.mul_inv_cancel _ (by grind)
  have zero : (min - min) / (max - min) = 0 := by rw [Rat.div_def]; grind
  unfold scale
  grind

theorem span_sound {f : Feature} {l : Limit} {s : Span} {v : Rat} (h : span f l = some s)
    (hv : l.Holds v) : s.Has (f.encode v) := by
  cases f with
  | flag => cases l <;> simp [span] at h <;> subst h <;>
      simp only [Limit.Holds, Span.Has, Feature.encode] at * <;> grind
  | real => cases l <;> simp [span] at h; subst h; exact hv
  | range min max =>
    by_cases hm : min < max
    · have hb := scale_bounds (v := v) hm
      cases l <;> simp [span, hm] at h <;> subst h <;>
        simp only [Limit.Holds, Span.Has, Feature.encode] at *
      · exact hb
      · exact ⟨scale_mono hm hv, hb.2⟩
      · exact ⟨hb.1, scale_mono hm hv⟩
      · exact ⟨scale_mono hm hv.1, scale_mono hm hv.2⟩
    · simp [span, hm] at h

theorem spans_sound : ∀ {fs : List Feature} {ls : List Limit} {box : List Span} {input : List Rat},
    spans fs ls = some box → Hold ls input → Inside box (encode fs input)
  | [], [], _, [], h, _ => by simp [spans] at h; subst h; trivial
  | f :: fs, l :: ls, box, v :: vs, h, hv => by
    simp only [spans] at h
    split at h
    · rename_i s ss hs hss
      simp at h
      subst h
      exact ⟨span_sound hs hv.1, spans_sound hss hv.2⟩
    · simp at h

/-- What the checker accepts is true for every input within the limits. -/
theorem Network.sound {net : Network} {limits : List Limit} {expected : List Bool}
    {input : List Rat} (proofs : List Proof) (h : net.check limits expected proofs = true)
    (hi : Hold limits input) : net.Answers input expected := by
  intro logits ⟨hidden, hh, hy⟩
  unfold Network.check at h
  split at h
  · exact Network.keepsAll_sound (spans_sound ‹_› hi) hh h hy
  · simp at h

theorem layer_exact {f : Rat → Rat} {slack : Rat} (hs : 0 ≤ slack) (x : List Rat) :
    ∀ ns : List Neuron, Layer f slack x ns (ns.map fun n => f (dot n.weights x + n.bias))
  | [] => trivial
  | _ :: ns => ⟨by grind, layer_exact hs x ns⟩

theorem reads_exact : ∀ {ys : List Rat} {bs : List Bool}, Reads ys bs →
    ys.map (fun y => decide (0 < y)) = bs
  | [], [], _ => rfl
  | y :: ys, b :: bs, h => by
    have := reads_exact h.2
    have := h.1
    cases b <;> simp at * <;> grind

/-- The slack covers the case that nothing is rounded at all. -/
theorem Network.Answers.exact {net : Network} {input : List Rat} {expected : List Bool}
    (h : net.Answers input expected) (h₁ : 0 ≤ net.hiddenSlack) (h₂ : 0 ≤ net.outputSlack) :
    net.run input = expected := by
  have := reads_exact (h _ ⟨_, layer_exact h₁ _ _, layer_exact h₂ _ _⟩)
  simpa [Network.run, Function.comp_def] using this

end Nemalite

//! Test support shared by the suffix-drafter harnesses: the structured
//! (tool-calling) prompt the suffix drafter is measured on, the recorded
//! greedy stream the offline evaluator reads, and the offline evaluator.

pub mod stream;
pub mod structured;
pub mod suffix_eval;

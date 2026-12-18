//! The structured-output prompt the suffix drafter is measured on
//! (W9-SUFFIX, `.agents/tasks/w9-suffix-drafter-2026-12-17.md`).
//!
//! **What makes it structured.** An agentic tool loop: a `create_invoice` tool
//! schema, three ledger rows already recorded as `<tool_call>` messages with
//! their `<tool_response>` results, and a fourth row the model is asked to
//! record. The fourth call repeats the first three's boilerplate — the same
//! function name, the same parameter names, the same constant values — with
//! only `amount`, `date` and `vendor` differing, which is the repetition a
//! suffix / n-gram drafter (and the peer engine's `--suffix-draft`) exists for.
//!
//! The prompt is rendered through the checkpoint's own `chat_template.jinja`
//! with `enable_thinking: false` (the assistant continues directly with the
//! tool call), and tokenized with the checkpoint's `tokenizer.json`, so the
//! token stream the drafter sees is the one a served request would have.

use std::path::Path;

use inferno_host::template::{ChatTemplate, RenderContext};
use inferno_host::tokenizer::Tokenizer;

/// One ledger row: the three fields that differ between the recorded rows.
struct Row {
    date: &'static str,
    vendor: &'static str,
    amount: &'static str,
    invoice_id: &'static str,
}

/// The four ledger rows. The first three are in the prompt as recorded calls;
/// the fourth is what the model is asked to record.
const ROWS: [Row; 4] = [
    Row {
        date: "2024-01-15",
        vendor: "Acme Corp",
        amount: "1200.00",
        invoice_id: "INV-1001",
    },
    Row {
        date: "2024-01-16",
        vendor: "Globex Ltd",
        amount: "840.50",
        invoice_id: "INV-1002",
    },
    Row {
        date: "2024-01-17",
        vendor: "Initech GmbH",
        amount: "2310.75",
        invoice_id: "INV-1003",
    },
    Row {
        date: "2024-01-18",
        vendor: "Contoso Inc",
        amount: "1550.25",
        invoice_id: "INV-1004",
    },
];

/// The tool the assistant calls: one function with the invoice's fields.
///
/// The property descriptions are the schema's own words and are what makes the
/// prompt a realistic size (~300 tokens of schema); the parameter names are
/// what the tool call repeats.
fn tools() -> serde_json::Value {
    serde_json::json!([{
        "type": "function",
        "function": {
            "name": "create_invoice",
            "description": "Record one ledger row as an invoice in the accounts-receivable system. Call this tool once per row, with every parameter filled in.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {
                        "type": "number",
                        "description": "Gross amount of the invoice in the row's currency, with two decimal places."
                    },
                    "approved_by": {
                        "type": "string",
                        "description": "Name of the automated approver that signed the entry off; always ledger-bot for imported rows."
                    },
                    "cost_center": {
                        "type": "string",
                        "description": "Cost center the expense is booked against; always operations for ledger imports."
                    },
                    "currency": {
                        "type": "string",
                        "description": "Three-letter ISO currency code of the amount; always EUR for this ledger."
                    },
                    "date": {
                        "type": "string",
                        "description": "Invoice date in YYYY-MM-DD form, exactly as it appears in the ledger row."
                    },
                    "notes": {
                        "type": "string",
                        "description": "Free-text note stored beside the invoice; ledger imports use one fixed sentence."
                    },
                    "payment_terms": {
                        "type": "string",
                        "description": "Payment terms code; always net30 for this ledger."
                    },
                    "status": {
                        "type": "string",
                        "enum": ["draft", "open", "paid", "void"],
                        "description": "Invoice status; new ledger imports are always open."
                    },
                    "tax_code": {
                        "type": "string",
                        "description": "Tax code applied to the invoice; always VAT-20 for this ledger."
                    },
                    "vendor": {
                        "type": "string",
                        "description": "Vendor name exactly as it appears in the ledger row."
                    }
                },
                "required": [
                    "amount", "approved_by", "cost_center", "currency", "date",
                    "notes", "payment_terms", "status", "tax_code", "vendor"
                ]
            }
        }
    }])
}

/// The arguments of one recorded call: the row's three varying fields and the
/// same constant boilerplate on every call.
fn call_arguments(row: &Row) -> serde_json::Value {
    serde_json::json!({
        "amount": row.amount.parse::<f64>().expect("an amount"),
        "approved_by": "ledger-bot",
        "cost_center": "operations",
        "currency": "EUR",
        "date": row.date,
        "notes": "Automatic entry created from the ledger import. Do not edit manually.",
        "payment_terms": "net30",
        "status": "open",
        "tax_code": "VAT-20",
        "vendor": row.vendor
    })
}

/// The tool's response for one recorded call: the fields echoed back.
fn tool_response(row: &Row) -> String {
    serde_json::json!({
        "ok": true,
        "invoice_id": row.invoice_id,
        "amount": row.amount.parse::<f64>().expect("an amount"),
        "currency": "EUR",
        "date": row.date,
        "status": "open",
        "cost_center": "operations",
        "payment_terms": "net30",
        "tax_code": "VAT-20",
        "approved_by": "ledger-bot",
        "vendor": row.vendor
    })
    .to_string()
}

/// The wire messages: the ledger list, three recorded calls with their
/// responses, and the request to record the fourth row.
pub fn messages() -> serde_json::Value {
    let mut list = String::from("Ledger rows to record:\n");
    for (index, row) in ROWS.iter().enumerate() {
        list.push_str(&format!(
            "{}. {} | {} | {} | EUR\n",
            index + 1,
            row.date,
            row.vendor,
            row.amount
        ));
    }
    let mut messages = vec![
        serde_json::json!({
            "role": "system",
            "content": "You record ledger rows as invoices by calling the create_invoice tool. Call the tool once per row with every parameter filled in and write nothing else."
        }),
        serde_json::json!({
            "role": "user",
            "content": format!("{list}\nRecord row 1 now.")
        }),
    ];
    for (index, row) in ROWS.iter().take(3).enumerate() {
        messages.push(serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "create_invoice",
                    "arguments": call_arguments(row)
                }
            }]
        }));
        messages.push(serde_json::json!({
            "role": "tool",
            "content": tool_response(row)
        }));
        messages.push(serde_json::json!({
            "role": "user",
            "content": format!("Row {} recorded. Record row {} now.", index + 1, index + 2)
        }));
    }
    serde_json::Value::Array(messages)
}

/// The rendered prompt text, ready to tokenize.
pub fn text(directory: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let template = ChatTemplate::from_file(directory.join("chat_template.jinja"))?;
    let messages = messages();
    Ok(template.render(&RenderContext {
        messages: &messages,
        tools: Some(&tools()),
        add_generation_prompt: true,
        enable_thinking: Some(false),
    })?)
}

/// The prompt's token ids from the checkpoint's own tokenizer.
pub fn tokens(directory: &Path) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let tokenizer = Tokenizer::from_model_directory(directory)?;
    let text = text(directory)?;
    Ok(tokenizer.encode(&text)?)
}

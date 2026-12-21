//! Temporary W17-FIRSTDRAFT probe: prompt B's served (chat-templated) token
//! ids and the probe's completion streams, decoded through the checkpoint's
//! tokenizer. No GPU.

use inferno_server::template::{ChatTemplate, RenderContext};
use inferno_server::tokenizer::Tokenizer;

const PROMPT_B: [u32; 16] = [
    1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303,
];

const STREAM_CHAT: [u32; 24] = [
    15771, 49942, 13, 353, 668, 24660, 46839, 310, 279, 2614, 15694, 303, 660, 14090, 25, 271, 16,
    13, 2972, 1536, 2601, 367, 1255, 92217,
];

const STREAM_RAW: [u32; 15] = [
    279, 1534, 1067, 13, 271, 332, 10492, 64700, 198, 12, 1510, 67752, 3778, 63, 1892,
];

#[test]
fn print_prompt_b_ids() {
    let dir = std::path::PathBuf::from(
        std::env::var("INFERNO_MODEL_DIR").expect("INFERNO_MODEL_DIR"),
    );
    let tokenizer = Tokenizer::from_model_directory(&dir).expect("tokenizer");
    let template = ChatTemplate::from_file(dir.join("chat_template.jinja")).expect("template");
    let content = tokenizer.decode(&PROMPT_B);
    eprintln!("B text: {content:?}");
    let messages = serde_json::json!([{"role": "user", "content": content}]);
    let text = template
        .render(&RenderContext {
            messages: &messages,
            tools: None,
            add_generation_prompt: true,
            enable_thinking: Some(false),
        })
        .expect("renders");
    eprintln!("rendered: {text:?}");
    let ids = tokenizer.encode(&text).expect("encodes");
    eprintln!("ids ({}): {:?}", ids.len(), ids);
    eprintln!("chat completion: {:?}", tokenizer.decode(&STREAM_CHAT));
    eprintln!("raw completion: {:?}", tokenizer.decode(&STREAM_RAW));
    for id in [10046u32, 24660, 440, 668, 49942, 13, 353, 3668, 25, 15771] { eprintln!("  id {id} -> {:?}", tokenizer.decode(&[id])); }
    // Decode each token of the chat stream to see the pieces.
    eprintln!("chat stream pieces:");
    for (i, id) in STREAM_CHAT.iter().enumerate() {
        eprintln!("  {i}: {id} {:?}", tokenizer.decode(&[*id]));
    }
}

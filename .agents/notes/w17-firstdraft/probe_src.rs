//! Temporary W17-FIRSTDRAFT diagnostic 2: the fixed k=2 round where the
//! second draft fails, and teacher-forced controls at the same positions.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use inferno_host::engine::mtp::{draft_prefill, run_mtp_round};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, LoadedModel, Session};

const CONTEXT_TOKENS: u32 = 4_096;

/// Prompt B through the checkpoint's chat template with `enable_thinking: false`.
const PROMPT_B_CHAT: [u32; 28] = [
    248045, 846, 198, 767, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11,
    321, 30246, 303, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271,
];

const ID_WAIT: Duration = Duration::from_secs(120);

fn share(tail: bool, outboxes: &[Sender<u32>], inbox: &Receiver<u32>, id: u32) -> u32 {
    if tail {
        for outbox in outboxes {
            let _ = outbox.send(id);
        }
        id
    } else {
        inbox
            .recv_timeout(ID_WAIT)
            .expect("the tail broadcast an id")
    }
}

struct RankJob<'a> {
    model: &'a mut LoadedModel,
    rank: u32,
    tail: bool,
    outboxes: Vec<Sender<u32>>,
    inbox: Receiver<u32>,
}

// SAFETY: one model per thread, consumed there.
unsafe impl Send for RankJob<'_> {}

impl RankJob<'_> {
    fn run(self) -> (Vec<String>, Vec<u32>) {
        let RankJob {
            model,
            rank,
            tail,
            outboxes,
            inbox,
        } = self;
        let mut out = Vec::new();
        out.push(format!("rank {rank} loaded"));

        // 1. The fixed k=2 8-round trace.
        let mut stream = Vec::new();
        {
            let prompt = &PROMPT_B_CHAT;
            let mut sequence = model.sequence(prompt).expect("opens");
            let opened = sequence.open_report();
            let mut pending = share(tail, &outboxes, &inbox, opened.next_token);
            stream.push(pending);
            let _ = draft_prefill(&mut sequence, prompt).expect("draft prefill");
            let mut last_row = 27u32;
            let mut last_token = prompt[27];
            let mut last_position = 27u32;
            for index in 0..8 {
                let start = sequence.position();
                let round = run_mtp_round(
                    &mut sequence,
                    pending,
                    last_row,
                    last_token,
                    last_position,
                    2,
                )
                .expect("round");
                let after = sequence.position();
                out.push(format!(
                    "ROUNDS: round {index} start {start} seed(row {last_row} tok {last_token} pos {last_position}) pending {pending} -> drafts {:?} verified {:?} drafted {} emitted {:?} pos_after {after} refill {}",
                    round.drafts,
                    round.verify.verified,
                    round.verify.drafted,
                    round.emitted,
                    round.verify.refill_ns > 0
                ));
                stream.extend_from_slice(&round.emitted);
                pending = *round.emitted.last().expect("id");
                last_row = round.last_row;
                last_token = round.last_token;
                last_position = after - 1;
            }
            sequence.close();
        }

        // 2. Reproduce round 0 and round 1 manually, then teacher-forced
        //    controls at positions 31, 32 and 33 with the true target hidden
        //    rows from the verify that ended round 1.
        {
            let prompt = &PROMPT_B_CHAT;
            let mut sequence = model.sequence(prompt).expect("opens");
            let pending0 = share(tail, &outboxes, &inbox, sequence.open_report().next_token);
            let _ = draft_prefill(&mut sequence, prompt).expect("draft prefill");
            // Round 0 chain.
            sequence.seed_draft(27, 27).expect("seed r0");
            let _ = sequence.draft_advance(prompt[27]).expect("advance r0");
            let (d00, _) = sequence.draft_step(pending0).expect("r0 step1");
            let (d01, _) = sequence.draft_step(d00).expect("r0 step2");
            let (verified0, _) = sequence
                .verify(&[pending0, d00, d01])
                .expect("verify r0");
            out.push(format!(
                "MANUAL: r0 pending {pending0} drafts [{d00}, {d01}] verified {verified0:?} position {}",
                sequence.position()
            ));
            let pending1 = verified0[2];
            // Round 1 chain (seed row 2 = target h at position 30, token d01 at
            // position 30).
            sequence.seed_draft(2, 30).expect("seed r1");
            let (p1, _) = sequence.draft_step(d01).expect("r1 step0");
            let (d10, _) = sequence.draft_step(pending1).expect("r1 step1");
            let (d11, _) = sequence.draft_step(d10).expect("r1 step2");
            out.push(format!(
                "MANUAL: r1 step0 pred {p1} (pending {pending1}); drafts [{d10}, {d11}]"
            ));
            let (verified1, _) = sequence
                .verify(&[pending1, d10, d11])
                .expect("verify r1");
            out.push(format!(
                "MANUAL: r1 verify [{pending1}, {d10}, {d11}] -> {verified1:?}; position {}",
                sequence.position()
            ));
            // After that verify, state.hyper rows 0/1/2 are the target hidden
            // rows of tokens at positions 31/32/33.
            sequence.seed_draft(0, 31).expect("seed tf31");
            let (tf31, _) = sequence.draft_step(pending1).expect("tf31");
            out.push(format!(
                "TF: pos31 (target h31, token {}) -> {tf31} vs verified1[0] {}",
                pending1, verified1[0]
            ));
            sequence.seed_draft(1, 32).expect("seed tf32");
            let (tf32, _) = sequence.draft_step(d10).expect("tf32");
            out.push(format!(
                "TF: pos32 (target h32, token {d10}) -> {tf32} vs verified1[1] {}",
                verified1[1]
            ));
            sequence.seed_draft(2, 33).expect("seed tf33");
            let (tf33, _) = sequence.draft_step(d11).expect("tf33");
            out.push(format!(
                "TF: pos33 (target h33, token {d11}) -> {tf33} vs verified1[2] {}",
                verified1[2]
            ));
            sequence.close();
        }

        // 3. The all-teacher-forced variant at position 32: the 33-token prompt
        //    [prompt, "Under", "stood", ".", " I", " will"], draft_prefill over
        //    every row, seed h_32 from the prefill row 32 and step the token at
        //    position 32 (" will").
        {
            let mut prompt33 = PROMPT_B_CHAT.to_vec();
            prompt33.extend_from_slice(&[15771, 49942, 13, 353, 668]);
            let mut sequence = model.sequence(&prompt33).expect("opens 33");
            let pending33 = share(tail, &outboxes, &inbox, sequence.open_report().next_token);
            let pre = draft_prefill(&mut sequence, &prompt33).expect("draft prefill 33");
            out.push(format!(
                "PREFILL33: next_token {pending33}; draft_prefill last id {}",
                pre.last().copied().unwrap_or(0)
            ));
            sequence.seed_draft(32, 32).expect("seed prefill33");
            let (tf_pre, _) = sequence.draft_step(668).expect("tf prefill33");
            out.push(format!(
                "PREFILL33: pos32 (prefill h32, token 668) -> {tf_pre} (pending33 {pending33})"
            ));
            sequence.close();
        }
        (out, stream)
    }
}

#[test]
fn w17_probe2() {
    if std::env::var("INFERNO_SHARD_LOAD").as_deref() != Ok("1") {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1");
        return;
    }
    let Some(directory): Option<PathBuf> = checkpoint_directory() else {
        eprintln!("SKIP: set INFERNO_MODEL_DIR");
        return;
    };
    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("plan");
    let rank_count = plan.rank_count();
    assert_eq!(4, rank_count);
    let mut devices: Vec<DeviceSession> = (0..rank_count)
        .map(DeviceSession::open)
        .collect::<Result<_, _>>()
        .expect("devices");
    let mut options = LoadOptions::replica(CONTEXT_TOKENS);
    options.dense_mode = DenseMode::LayerSplit;
    let load = load_with(&mut plan, &directory, &options, &mut devices).expect("load");
    let mut models: Vec<LoadedModel> = Vec::with_capacity(rank_count as usize);
    for rank in 0..rank_count as usize {
        let copies = load.ranks[rank].copies.clone();
        models.push(
            LoadedModel::open(&plan, &mut devices[rank], rank as u32, &copies).expect("rank"),
        );
    }
    LoadedModel::connect_cluster(&mut models).expect("connect");
    let results: Vec<(Vec<String>, Vec<u32>)> = {
        let tail = models.len() - 1;
        let mut pipes: Vec<(Sender<u32>, Option<Receiver<u32>>)> = (0..models.len())
            .map(|_| {
                let (sender, receiver) = channel::<u32>();
                (sender, Some(receiver))
            })
            .collect();
        std::thread::scope(|scope| {
            let handles: Vec<_> = models
                .iter_mut()
                .enumerate()
                .map(|(rank, model)| {
                    let outboxes: Vec<Sender<u32>> = pipes
                        .iter()
                        .enumerate()
                        .filter(|(peer, _)| *peer != rank)
                        .map(|(_, (sender, _))| sender.clone())
                        .collect();
                    let inbox = pipes[rank].1.take().expect("one receiver per rank");
                    let job = RankJob {
                        model,
                        rank: rank as u32,
                        tail: rank == tail,
                        outboxes,
                        inbox,
                    };
                    scope.spawn(move || job.run())
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("rank thread"))
                .collect()
        })
    };
    for (rank, (lines, _)) in results.iter().enumerate() {
        if rank == results.len() - 1 {
            for line in lines {
                eprintln!("{line}");
            }
        }
    }
    for rank in 0..results.len() {
        assert_eq!(results[rank].1, results[0].1, "rank {rank} stream differs");
    }
}

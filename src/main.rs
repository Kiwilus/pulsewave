use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossterm::{
    event::{self, Event, KeyCode},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
    Terminal,
};
use ringbuf::{
    traits::{Consumer, Producer, Split},
    HeapRb,
};
use rustfft::{num_complex::Complex, FftPlanner};
use std::{
    io::{self, Stdout},
    time::{Duration, Instant},
};

const FFT_SIZE: usize = 1024;
const NUM_BARS: usize = 48;
const SMOOTHING: f32 = 0.35; // higher = snappier, lower = smoother

/*
Step 1: open the default input device and stream samples into a
lock-free ring buffer. Returns the consumer half + the sample rate,
which the FFT/binning stage needs for correct frequency mapping.
*/
fn start_audio_capture() -> (ringbuf::HeapCons<f32>, f32) {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .expect("no input device available");
    let config = device
        .default_input_config()
        .expect("no default input config");
    let sample_rate = config.sample_rate().0 as f32;

    let rb = HeapRb::<f32>::new(8192);
    let (mut producer, consumer) = rb.split();

    let stream = device
        .build_input_stream(
            &config.into(),
            move |data: &[f32], _| {
                for &sample in data {
                    // if the buffer is full we just drop samples rather than block the audio callback
                    let _ = producer.try_push(sample);
                }
            },
            move |err| eprintln!("stream error: {err}"),
            None,
        )
        .expect("failed to build input stream");

    stream.play().expect("failed to start stream");

    // Leak the stream so it keeps running for the life of the program.
    std::mem::forget(stream);

    (consumer, sample_rate)
}

/*
Step 2: windowed FFT -> magnitude spectrum and positive frequencies only
*/
fn compute_spectrum(samples: &[f32]) -> Vec<f32> {
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(samples.len());

    let mut buffer: Vec<Complex<f32>> = samples
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let w = 0.5
                - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (samples.len() - 1) as f32).cos();
            Complex::new(s * w, 0.0)
        })
        .collect();

    fft.process(&mut buffer);

    buffer[..buffer.len() / 2]
        .iter()
        .map(|c| c.norm())
        .collect()
}

/*
Step 3: group raw FFT bins into `num_bars` logarithmically-spaced bars,
then compress the result with a log scale so quiet content is visible.
*/
fn bin_to_bars(spectrum: &[f32], num_bars: usize, sample_rate: f32) -> Vec<f32> {
    let min_freq = 20.0_f32;
    let max_freq = sample_rate / 2.0;
    let mut bars = vec![0.0; num_bars];

    for i in 0..num_bars {
        let f_low = min_freq * (max_freq / min_freq).powf(i as f32 / num_bars as f32);
        let f_high = min_freq * (max_freq / min_freq).powf((i + 1) as f32 / num_bars as f32);

        let bin_low = (f_low / max_freq * spectrum.len() as f32) as usize;
        let bin_high = ((f_high / max_freq * spectrum.len() as f32) as usize).max(bin_low + 1);

        let slice = &spectrum[bin_low.min(spectrum.len())..bin_high.min(spectrum.len())];
        let peak = slice.iter().cloned().fold(0.0_f32, f32::max);

        // log compression: dB ish scale so quiet audio isn't invisible
        bars[i] = (1.0 + peak).ln();
    }
    bars
}

/*
Step 4: render bars as terminal lines using block characters.
`heights` are 0.0..=1.0 normalized bar levels.
*/
const SUB_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

fn render_bars(levels: &[f32], max_height: usize) -> Vec<Line<'static>> {
    /*
    each row is built top-to-bottom; each bar can fill full rows plus
    one partial row using the sub-block characters for finer resolution
    */
    let scaled: Vec<f32> = levels
        .iter()
        .map(|&v| v.clamp(0.0, 1.0) * max_height as f32)
        .collect();

    (0..max_height)
        .rev()
        .map(|row| {
            let spans: Vec<Span> = scaled
                .iter()
                .map(|&h| {
                    let filled = h - row as f32;
                    let ch = if filled >= 1.0 {
                        '█'
                    } else if filled > 0.0 {
                        let idx = (filled * SUB_BLOCKS.len() as f32) as usize;
                        SUB_BLOCKS[idx.min(SUB_BLOCKS.len() - 1)]
                    } else {
                        ' '
                    };
                    let color = Color::White;

                    Span::styled(format!("{ch} "), Style::default().fg(color))
                })
                .collect();
            Line::from(spans)
        })
        .collect()
}

fn setup_terminal() -> io::Result<Terminal<CrosstermBackend<Stdout>>> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    Terminal::new(CrosstermBackend::new(stdout))
}

fn restore_terminal(terminal: &mut Terminal<CrosstermBackend<Stdout>>) -> io::Result<()> {
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()
}

fn main() -> io::Result<()> {
    let (mut consumer, sample_rate) = start_audio_capture();

    let mut terminal = setup_terminal()?;

    // make sure the terminal is restored even if we panic mid-render
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
        default_hook(info);
    }));

    let mut sample_window: Vec<f32> = Vec::with_capacity(FFT_SIZE);
    let mut smoothed_bars = vec![0.0_f32; NUM_BARS];
    let mut running_max: f32 = 1.0;

    let frame_time = Duration::from_millis(16); // ~60fps
    let mut last_frame = Instant::now();

    loop {
        // quit on q or Esc
        if event::poll(Duration::from_millis(1))?
            && let Event::Key(key) = event::read()? {
                if matches!(key.code, KeyCode::Char('q') | KeyCode::Esc) {
                    break;
                }
            }


        // drain available samples into our working window
        while let Some(sample) = consumer.try_pop() {
            sample_window.push(sample);
            if sample_window.len() >= FFT_SIZE {
                break;
            }
        }

        if last_frame.elapsed() >= frame_time && sample_window.len() >= FFT_SIZE {
            let spectrum = compute_spectrum(&sample_window[..FFT_SIZE]);
            let raw_bars = bin_to_bars(&spectrum, NUM_BARS, sample_rate);
            sample_window.clear();

            // adapt normalization to the loudest bar we've seen recently
            let frame_max = raw_bars.iter().cloned().fold(0.0_f32, f32::max);
            running_max = (running_max * 0.98).max(frame_max).max(0.05);

            for i in 0..NUM_BARS {
                let target = raw_bars[i] / running_max;
                // exponential smoothing: fast attack, slow decay
                if target > smoothed_bars[i] {
                    smoothed_bars[i] = target;
                } else {
                    smoothed_bars[i] = smoothed_bars[i] * (1.0 - SMOOTHING) + target * SMOOTHING;
                }
            }

            terminal.draw(|f| {
                let area = f.size();
                let chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Min(0), Constraint::Length(1)])
                    .split(area);

                let viz_height = chunks[0].height.saturating_sub(2) as usize;
                let lines = render_bars(&smoothed_bars, viz_height.max(1));
                let block = Block::default().borders(Borders::ALL).title(" pulsewave ");
                f.render_widget(Paragraph::new(lines).block(block), chunks[0]);

                let status = Paragraph::new("q / esc to quit");
                f.render_widget(status, chunks[1]);
            })?;

            last_frame = Instant::now();
        }
    }

    restore_terminal(&mut terminal)?;
    Ok(())
}

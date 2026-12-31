'use strict';

const $ = id => document.getElementById(id);
const classes = ['Normal', 'Outer race', 'Inner race', 'Ball fault'];
const visibleWindows = 12;

const left = 62;
const right = 8;
const frames = [];
let controller;
let started;
let info;
let processed = 0;
let evaluated = 0;
let mistakes = 0;
let preprocessing = 0;
let inference = 0;
let normal = 0;

const palette = Array.from({length:256}, (_, i) => {
  const stops = [[68,1,84],[65,68,135],[42,120,142],[34,168,132],[122,209,81],[253,231,37]];
  const position = i / 51;
  const index = Math.min(4, Math.floor(position));
  return stops[index].map((value, channel) =>
    Math.round(value + (stops[index+1][channel] - value) * (position - index)));
});

// Radix-2 FFT for the 256-sample STFT and zero-padded wavelet convolution.
function fft(real, imag, inverse = false) {
  const n = real.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imag[i], imag[j]] = [imag[j], imag[i]];
    }
  }
  for (let span = 2; span <= n; span *= 2) {
    const half = span / 2;
    for (let k = 0; k < half; k++) {
      const angle = (inverse ? 2 : -2) * Math.PI * k / span;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      for (let i = k; i < n; i += span) {
        const j = i + half;
        const re = real[j] * cos - imag[j] * sin;
        const im = real[j] * sin + imag[j] * cos;
        real[j] = real[i] - re;
        imag[j] = imag[i] - im;
        real[i] += re;
        imag[i] += im;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      real[i] /= n;
      imag[i] /= n;
    }
  }
}

function spectrogram(signal) {
  const rows = Array.from({length:129}, () => []);
  for (let center = 0; center <= signal.length; center += 128) {
    const real = new Float64Array(256);
    const imag = new Float64Array(256);
    for (let i = 0; i < 256; i++) {
      const hann = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / 256);
      real[i] = (signal[center + i - 128] ?? 0) * hann;
    }
    fft(real, imag);
    for (let bin = 0; bin <= 128; bin++) {
      rows[128-bin].push(Math.hypot(real[bin], imag[bin]));
    }
  }
  return rows;
}

function scalogram(signal, fs) {
  const n = 2 ** Math.ceil(Math.log2(signal.length * 2));
  const real = new Float64Array(n);
  const imag = new Float64Array(n);
  real.set(signal);
  fft(real, imag);
  // Real Morlet wavelet with angular center frequency 5, scales 1–128.
  const bands = new Map();
  const rows = [];
  for (let row = 180; row >= 0; row--) {
    const hz = row * fs / 360;
    const scale = Math.round(5 * fs / (2 * Math.PI * hz));
    if (scale > 128) {
      rows.push(new Float64Array(signal.length / 2));
      continue;
    }
    if (!bands.has(scale)) {
      const re = new Float64Array(n);
      const im = new Float64Array(n);
      for (let k = 0; k < n; k++) {
        const omega = 2 * Math.PI * Math.min(k,n-k) / n;
        const offset = omega * scale - 5;
        const weight = Math.sqrt(scale) * Math.exp(-0.5 * offset * offset);
        re[k] = real[k] * weight;
        im[k] = imag[k] * weight;
      }
      fft(re, im, true);
      const band = new Float64Array(signal.length / 2);
      for (let i = 0; i < band.length; i++) band[i] = Math.abs(re[2*i]);
      bands.set(scale, band);
    }
    rows.push(bands.get(scale));
  }
  return rows;
}

function chartImage(samples, transform, fs) {
  const mean = samples.reduce((sum, value) => sum + value, 0) / samples.length;
  const signal = Float64Array.from(samples, value => value - mean);
  const rows = transform === 'scalogram' ? scalogram(signal, fs) : spectrogram(signal);
  let peak = 0;
  for (const row of rows) peak = Math.max(peak, Math.max(...row));
  return rows.map(row => Uint8Array.from(row, value => Math.round(255 * value / (peak || 1))));
}

function makeTile(rows) {
  const tile = document.createElement('canvas');
  tile.width = rows[0].length;
  tile.height = rows.length;
  const context = tile.getContext('2d');
  const pixels = context.createImageData(tile.width, tile.height);
  rows.forEach((row, y) => {
    row.forEach((value, x) => {
      const offset = (y * tile.width + x) * 4;
      pixels.data.set(palette[value], offset);
      pixels.data[offset + 3] = 255;
    });
  });
  context.putImageData(pixels, 0, 0);
  return tile;
}

function plot(canvas, labels) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const w = width - left - right;
  const h = height - 16;
  ctx.fillStyle = '#091427';
  ctx.fillRect(left, 8, w, h);
  ctx.strokeStyle = '#203448';
  ctx.fillStyle = '#9eb3c3';
  ctx.font = '11px Consolas, monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.beginPath();
  for (let i = 0; i <= 12; i++) {
    const x = left + w * i / 12;
    ctx.moveTo(x,8);
    ctx.lineTo(x,h + 8);
  }
  labels.forEach((label,i) => {
    const y = 8 + h * i / (labels.length - 1);
    ctx.fillText(label, left - 9, y);
    ctx.moveTo(left,y);
    ctx.lineTo(left+w,y);
  });
  ctx.stroke();
  return {ctx,w,h};
}

function render() {
  const limit = frames.at(-1)?.peak || 1;
  const amplitude = [1,.5,0,-.5,-1].map(n => Number((limit*n).toPrecision(3)).toString());
  const wave = plot($('wave'), amplitude);
  const heat = plot($('heat'), ['6000 Hz','5000','4000','3000','2000','1000','0']);
  const slots = Math.min(visibleWindows, info?.total_windows || visibleWindows);
  const current = frames.slice(-1);
  const interval = info ? info.hop / info.fs : 2048 / 12000;
  const ticks = $('axis').clientWidth < 380 ? 2 : 4;
  $('axis').replaceChildren();
  for (let i = 0; i <= ticks; i++) {
    const tick = document.createElement('span');
    tick.textContent = ((i/ticks)*interval).toFixed(2) + ' s';
    $('axis').append(tick);
  }
  const trace = wave.ctx;
  trace.strokeStyle = '#41dde0';
  trace.lineWidth = 1;
  trace.beginPath();
  const stride = wave.w;
  current.forEach((frame, i) => {
    const x = left + i*stride;
    // Preserve short impulses when multiple samples share a screen pixel.
    const columns = Math.min(frame.samples.length, Math.max(1, Math.floor(stride)));
    for (let col = 0; col < columns; col++) {
      const begin = Math.floor(col * frame.samples.length / columns);
      const end = Math.floor((col+1) * frame.samples.length / columns);
      let low = Infinity;
      let high = -Infinity;
      for (let j = begin; j < end; j++) {
        low = Math.min(low, frame.samples[j]);
        high = Math.max(high, frame.samples[j]);
      }
      const px = x + stride * col / columns;
      trace.lineTo(px, 8 + wave.h * (1 - high/limit)/2);
      trace.lineTo(px, 8 + wave.h * (1 - low/limit)/2);
    }
    const start = Math.round(i*stride);
    const end = Math.round((i+1)*stride);
    heat.ctx.drawImage(frame.tile, left+start, 8, end-start, heat.h);
  });
  trace.stroke();
  $('waiting').hidden = $('pending').hidden = frames.length > 0;
  drawTrack('predictions','label',slots);
  if ($('truth').checked) drawTrack('labels','gt_label',slots);
}

function drawTrack(id, key, slots) {
  const track = $(id);
  track.replaceChildren();
  for (let i=0; i<slots; i++) {
    const segment = document.createElement('span');
    const frame = frames[i];
    if (frame) {
      segment.className = 'c' + frame[key];
      segment.title = frame.t_start.toFixed(3) + ' s · ' + classes[frame[key]];
    }
    track.append(segment);
  }
}

function receive(data) {
  if (!Array.isArray(data.samples)) {
    throw new Error('Missing chart data. Restart the monitor server and refresh this page.');
  }
  if (data.samples.length !== info.win || !data.samples.every(Number.isFinite)) {
    throw new Error('Invalid vibration samples in window ' + data.window_idx);
  }
  const samples = new Float32Array(data.samples);
  let peak = 0;
  for (const value of samples) peak = Math.max(peak, Math.abs(value));
  const previous = frames.at(-1);
  if (previous) previous.tile = null;
  frames.push({
    samples, peak, tile:makeTile(chartImage(samples, $('transform').value, info.fs)), window_idx:data.window_idx,
    label:data.label, gt_label:data.gt_label, t_start:data.t_start
  });
  if (frames.length > visibleWindows) frames.shift();

  render();

  processed++;
  if (Number.isInteger(data.gt_label) && classes[data.gt_label] !== undefined) {
    evaluated++;
    if (data.label !== data.gt_label) mistakes++;
    $('accuracy').textContent = ((evaluated - mistakes) * 100 / evaluated).toFixed(1) + '%';
    $('missed').textContent = mistakes;
  }
  if (!data.is_fault) normal++;
  preprocessing += data.preproc_ms;
  inference += data.model_ms;
  $('normal').textContent = normal;
  $('faults').textContent = processed - normal;
  $('pre').textContent = (preprocessing/processed).toFixed(1) + ' ms';
  $('infer').textContent = (inference/processed).toFixed(1) + ' ms';
  $('progress').value = processed;
  $('count').textContent = processed + ' / ' + info.total_windows + ' windows';

  if (frames.at(-2)?.label === data.label) return;

  const log = $('log');
  const follow = log.scrollHeight - log.scrollTop - log.clientHeight <= 4;
  const row = document.createElement('div');
  row.className = 'row';
  const time = document.createElement('span');
  time.textContent = data.t_start.toFixed(3);
  const label = document.createElement('span');
  label.className = 'class c' + data.label;
  label.textContent = classes[data.label];
  if (data.below_threshold) {
    row.title = 'Below threshold. Original prediction: ' + classes[data.raw_label];
  }
  row.append(time, label);
  const stats = [
    data.confidence.toFixed(1) + '%',
    data.preproc_ms.toFixed(1),
    data.model_ms.toFixed(1)
  ];
  for (const value of stats) {
    const cell = document.createElement('span');
    cell.textContent = value;
    row.append(cell);
  }
  log.append(row);
  if (follow) log.scrollTop = log.scrollHeight;
}

function updateMethod() {
  const cwt = $('transform').value === 'scalogram';
  $('method').textContent = cwt ? 'CWT scalogram' : 'STFT spectrogram';
  $('heat').title = 'Frequency (Hz) vs time within the latest window (s). Color shows magnitude relative to the window peak.';
}

function reset() {
  frames.length = 0;
  info = null;
  evaluated = mistakes = 0;
  $('accuracy').textContent = $('missed').textContent = '—';
  processed = normal = preprocessing = inference = 0;
  $('normal').textContent = $('faults').textContent = '0';
  $('pre').textContent = $('infer').textContent = '—';
  $('timer').textContent = '00:00';
  $('toggle').hidden = $('reference').hidden = $('error').hidden = true;
  $('truth').checked = false;
  $('log').replaceChildren();
  $('progress').value = 0;
  $('count').textContent = '0 windows';
  updateMethod();
  render();
}

async function request(endpoint, body) {
  const response = await fetch(endpoint, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(body), signal:controller.signal
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || 'Request failed (HTTP ' + response.status + ')');
  }
  return response;
}

async function stream(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  while (true) {
    const {value,done} = await reader.read();
    if (done) throw new Error('Connection closed before analysis finished.');
    buffer += value;
    let boundary;
    while ((boundary = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0,boundary);
      buffer = buffer.slice(boundary+2);
      const [event,line] = block.split('\n');
      const data = JSON.parse(line.slice(5));
      if (event === 'event: meta') {
        info = data;
        $('progress').max = info.total_windows;
        $('toggle').hidden = !info.has_ground_truth;
        statusText('Streaming','active');
      }
      if (event === 'event: window') receive(data);
      if (event === 'event: error') throw new Error(data.message);
      if (event === 'event: done') return;
    }
  }
}

function statusText(label,state) {
  $('status').textContent = label;
  $('status').className = state;
}

function setBusy(busy) {
  $('start').hidden = busy;
  $('stop').hidden = !busy;
  for (const input of document.querySelectorAll('form input,form select')) input.disabled = busy;
}

$('controls').onsubmit = async event => {
  event.preventDefault();
  if (controller) return;
  const body = {
    signal_path:$('path').value.trim(), model_name:$('model').value,
    transform:$('transform').value, threshold:Number($('threshold').value)
  };
  reset();
  controller = new AbortController();
  setBusy(true);
  statusText('Loading','active');
  started = performance.now();
  const timer = setInterval(() => {
    const seconds = Math.floor((performance.now()-started)/1000);
    $('timer').textContent = [Math.floor(seconds/60),seconds%60].map(n=>String(n).padStart(2,'0')).join(':');
  },250);
  try {
    await stream(await request('/monitor-stream',body));
    statusText('Complete','done');
  } catch (error) {
    if (controller.signal.aborted) statusText('Stopped','');
    else {
      statusText('Error','error');
      $('error').textContent = error.message;
      $('error').hidden = false;
    }
  } finally {
    clearInterval(timer);
    controller = null;
    setBusy(false);
  }
};

$('threshold').oninput = () => { $('percent').textContent = $('threshold').value + '%'; };
$('stop').onclick = () => controller?.abort();
$('truth').onchange = () => {
  $('reference').hidden = !$('truth').checked;
  render();
};
$('transform').onchange = () => {
  if (frames.length) reset();
  else updateMethod();
};
new ResizeObserver(render).observe($('wave'));
reset();

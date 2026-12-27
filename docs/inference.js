/* Static Isaac Lab observations. All interactions stay in this page. */
(() => {
  'use strict';
  const {text} = window.guideI18n;
  const byId = id => document.getElementById(id);
  const views = [...document.querySelectorAll('#viewMode button')];
  const pins = [...document.querySelectorAll('#targets button')];
  const understanding = byId('understanding');
  const parallel = byId('parallel');
  const copy = byId('copyLaunch');
  let view = 'depth';
  let selected = 0;
  let resetCopy;

  // Front pixels sample the top faces. Depth and world XYZ are rounded to
  // millimetres using the recorded 16-bit depth and the front calibration.
  // Wrist markers locate the matching cubes visually in the second RGB view.
  const samples = [
    {pixel: [273, 284], depth: 613, world: [466, -62, 45], wrist: [236, 308], color: '#3478dc'},
    {pixel: [380, 326], depth: 566, world: [533, 73, 45], wrist: [429, 420], color: '#128259'},
    {pixel: [433, 280], depth: 618, world: [459, 151, 45], wrist: [510, 297], color: '#d64650'}
  ];

  function place(marker, [x, y]) {
    marker.style.left = (x + 0.5) / 640 * 100 + '%';
    marker.style.top = (y + 0.5) / 480 * 100 + '%';
  }

  function selectCube(index) {
    selected = index;
    const sample = samples[index];
    pins.forEach((pin, i) => pin.setAttribute('aria-pressed', i === index));
    const [x, y] = sample.world;
    // The top-down projection uses world X down and Y right (see spatial.py).
    const cloud = [(y + 500) / 1000 * 639, (x - 100) / 700 * 479];
    place(byId('correspondence'), {rgb: sample.wrist, depth: sample.pixel, cloud}[view]);
    byId('cubeName').textContent = pins[index].getAttribute('aria-label');
    byId('cubeName').style.setProperty('--cube', sample.color);
    byId('samplePixel').textContent = sample.pixel.join(', ');
    byId('sampleDepth').textContent = sample.depth + ' mm';
    byId('sampleWorld').textContent = sample.world.join(', ') + ' mm';
    byId('pixelCommand').textContent = 'image_delta ' + sample.pixel.join(' ') + ' 0.045 center';
  }

  function renderLaunch() {
    const args = ['./run.sh rua --headless --scene stack --control-mode delta', '--spatial-mode ' + view];
    if (understanding.checked) args.push('--task-understanding');
    if (!parallel.checked) args.push('--no-parallel-planning');
    byId('launchCommand').textContent = args.join(' ');
    byId('providerNote').textContent = understanding.checked ? text(
      'System 0 uses a separate Codex session by default. Running this command with a goal can send images and instructions to both Codex and DeepSeek.',
      'System 0 默认使用独立的 Codex 会话。运行此命令并下发目标后，图像和指令可能同时发送给 Codex 和 DeepSeek。'
    ) : text(
      'This page only builds the command. Running the agent requires Isaac Lab and a model provider. The default is DeepSeek.',
      '本页只生成命令。运行智能体需要 Isaac Lab 和模型服务，默认使用 DeepSeek。'
    );
    clearTimeout(resetCopy);
    copy.textContent = text('Copy command', '复制命令');
  }

  function renderView(mode) {
    view = mode;
    views.forEach(button => button.setAttribute('aria-pressed', button.dataset.view === view));
    const [title, scale, note] = {
      rgb: [text('Wrist RGB', '腕部 RGB'), '640 × 480', text(
        'The wrist camera shows the space between the jaws. The measurements below the images come from the recorded depth sample and are unavailable in RGB-only runs.',
        '腕部视角可查看夹爪之间的空间。图下的读数来自已记录的深度样本，仅启用 RGB 时没有这些测量值。'
      )],
      depth: [text('Front depth', '桌前深度'), '0.20 – 1.20 m', text(
        'Depth follows the front pixel grid. Blue is closer to the camera and red is farther away. The green cube has less optical depth even though all three top faces have the same height.',
        '深度图和桌前 RGB 的像素一一对应，蓝近红远。三个方块的顶面一样高，绿块沿相机光轴的深度却更小。'
      )],
      cloud: [text('Top-down height', '俯视高度'), '0 – 0.35 m', text(
        'Each cell shows the highest visible point in world coordinates. Blue is low, red is high and black is unknown. The arm can hide part of the table. Commands still use front RGB pixels.',
        '每格显示世界坐标中最高的可见点，蓝低红高，黑色表示未知。机械臂会遮挡部分桌面。指令仍然使用桌前 RGB 的像素坐标。'
      )]
    }[view];
    byId('viewName').textContent = title;
    byId('viewScale').textContent = scale;
    byId('viewNote').textContent = note;
    byId('sensorImage').src = 'media/view-' + (view === 'rgb' ? 'wrist' : view) + '.jpg';
    byId('sensorImage').alt = title;
    selectCube(selected);
    renderLaunch();
  }

  pins.forEach((button, index) => {
    place(button, samples[index].pixel);
    button.addEventListener('click', () => selectCube(index));
  });
  views.forEach(button => button.addEventListener('click', () => renderView(button.dataset.view)));
  parallel.addEventListener('change', renderLaunch);
  understanding.addEventListener('change', renderLaunch);
  copy.addEventListener('click', async () => {
    const command = byId('launchCommand');
    try {
      await navigator.clipboard.writeText(command.textContent);
      copy.textContent = text('Copied', '已复制');
    } catch {
      // File URLs and some browsers disallow clipboard writes.
      const range = document.createRange();
      range.selectNodeContents(command);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      copy.textContent = text('Copy selection', '请手动复制');
    }
    clearTimeout(resetCopy);
    resetCopy = setTimeout(renderLaunch, 2400);
  });
  document.addEventListener('guide:language', () => renderView(view));
  renderView(view);
})();

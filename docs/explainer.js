/* Each movie is an illustration, with a shared approach and a branch at 3.5 s. */
(() => {
  'use strict';
  const $ = selector => document.querySelector(selector);
  const all = selector => [...document.querySelectorAll(selector)];
  const duration = 12;
  const branch = 3.5;
  const seek = $('#seek');
  const rate = $('#rate');
  const stack = $('#stack');
  const change = $('#change');
  let movie = stack;
  let raf = 0;
  let lastCaption;
  let bars = [];
  const redPlan = [
    [0, 1.25, '规划抓取', '抓取'],
    [1.25, 3.5, '生成放置指令', '放置']
  ];
  const verification = [10.87, 12, '视觉复核', '复核'];
  const redMotion = [
    [1.25, 3.5, '接近红块', '接近'],
    [3.5, 5.1, '下探夹取', '夹取'],
    [5.1, 6.6, '抬升', '抬'],
    [6.6, 8.35, '移到绿块上方', '移动'],
    [8.35, 10.87, '放下并撤离', '放下']
  ];
  const blueMotion = [
    redMotion[0], [3.5, 4.38, '保持', '停'],
    [4.38, 5.76, '转向蓝块', '转向'],
    [5.76, 6.95, '下探夹取', '夹取'],
    [6.95, 8.03, '抬升', '抬'],
    [8.03, 8.86, '平移', '移'],
    [8.86, 10.87, '放下并撤离', '放下']
  ];
  const bluePlan = [
    ...redPlan, [3.5, 4.38, '重规划', '重算'],
    [4.38, 6.6, '生成放置指令', '放置'], verification
  ];
  const startCaptions = [
    [0, '接收任务', '先看红块和绿块的位置。模型拿到画面、机械臂位姿和你的指令，开始生成抓取动作。'],
    [1.25, '边想边动', '第一行抓取指令已完整，机械臂立刻出发。看上面重叠的两条色带，此时模型还在生成放置指令。']
  ];
  const endCaptions = [
    [9.58, '松开夹爪', '方块已经落在绿块上。夹爪松开，再向上撤离，让相机看清堆叠结果。'],
    [10.87, '视觉复核', '动作执行完毕，模型用新画面核对目标。若方块滑落，下一轮可以根据检查结果重新规划。'],
    [12, '任务完成', '本次示意中，复核确认方块已经叠好。拖动时间轴回看，或试试另一条抓取路径。']
  ];
  const redCaptions = [
    ...startCaptions,
    [3.5, '执行抓取', '放置指令已经在队列里等待。机械臂先对准红块，下探并合拢夹爪，同一批动作依次执行。'],
    [5.1, '抬起红块', '机械臂先把红块抬离桌面。抓取动作成功后，执行器才会取出下一条放置指令。'],
    [6.6, '执行放置', '执行器取出已经生成的放置指令，带着红块移到绿块上方。相机在运动中持续采集画面。'],
    ...endCaptions
  ];
  const blueCaptions = [
    ...startCaptions,
    [3.5, '实时抢占', '新指令改抓蓝块。运行时请求停止旧动作，打断原模型请求，取消旧任务。控制器暂时保持当前位置和夹爪指令。'],
    [4.38, '从原位转向', '根据新的观测，模型给出抓蓝块的第一条动作。机械臂直接从红块上方转向蓝块，无需先回到起点。'],
    [5.76, '执行新任务', '夹爪对准蓝块并闭合。新任务有独立的编号，旧任务迟到的模型输出会被丢弃。'],
    [6.95, '抬起蓝块', '控制器把蓝块抬离桌面。模型先前生成的放置指令已在队列中等待。'],
    [8.03, '执行放置', '抓取成功后，机械臂把蓝块移到绿块上方，再缓慢下降。两路相机持续记录画面。'],
    ...endCaptions
  ];

  for (let t = 0; t <= duration; t += 2) {
    const tick = document.createElement('span');
    tick.style.left = (t / duration * 100) + '%';
    tick.textContent = t + 's';
    $('#ruler').append(tick);
  }

  function makeLane(container, items) {
    container.replaceChildren();
    const width = container.clientWidth;
    for (const [from, to, label, short] of items) {
      const item = document.createElement('span');
      const portion = (to - from) / duration;
      item.style.left = (from / duration * 100) + '%';
      item.style.width = 'calc(' + (portion * 100) + '% - 2px)';
      const px = width * portion;
      const font = width > 750 ? 13 : 12;
      item.textContent = px >= label.length * font + 8 ? label :
        px >= short.length * 11 + 2 ? short : '';
      if (!item.textContent) {
        const icon = label === '视觉复核' ? 'eye' : 'wave';
        item.innerHTML = '<svg aria-hidden="true"><use href="#' + icon + '"/></svg>';
      }
      item.setAttribute('aria-label', from + ' 至 ' + to + ' 秒，' + label);
      container.append(item);
      bars.push({item, from, to});
    }
  }

  // Group adjacent physical motions when the screen cannot fit every label.
  function compactLanes(alt) {
    const plan = alt
      ? [[0,3.5,'规划红块'], [3.5,6.6,'改抓蓝块']]
      : [[0,1.25,'抓取'], [1.25,3.5,'放置']];
    const motion = alt
      ? [[1.25,3.5,'接近'], [3.5,5.76,'转向'], [5.76,8.03,'夹取'], [8.03,10.87,'放下']]
      : [[1.25,3.5,'接近'], [3.5,6.6,'抓起'], [6.6,10.87,'放到绿块上']];
    const labels = row => [row[0],row[1],row[2],row[2].slice(0,2)];
    makeLane($('#inference'), [...plan.map(labels), verification]);
    makeLane($('#motion'), motion.map(labels));
  }

  function drawLanes() {
    const alt = movie === change;
    bars = [];
    if ($('#scrub').clientWidth < 365) {
      compactLanes(alt);
    } else {
      makeLane($('#inference'), alt ? bluePlan : [...redPlan, verification]);
      makeLane($('#motion'), alt ? blueMotion : redMotion);
    }
    $('#branchMark').hidden = !alt;
    $('#switchGoal span').textContent = alt ? '看原任务' : '中途换目标';
    $('#switchGoal').setAttribute('aria-label', alt ? '看原任务，继续抓红块' : '中途换目标，跳到第 3.5 秒改抓蓝块');
    update();
  }

  function update(time = movie.currentTime) {
    const t = Math.min(duration, Math.max(0, time));
    const alt = movie === change;
    const switched = alt && t >= branch;
    const captions = alt ? blueCaptions : redCaptions;
    const caption = captions.filter(([start]) => t >= start).at(-1);
    if (lastCaption !== caption) {
      lastCaption = caption;
      $('#previous').disabled = caption === captions[0];
      $('#nextStep').disabled = caption === captions.at(-1);
      $('#phase').textContent = caption[1];
      $('#details').textContent = caption[2];
    }
    const rounded = t.toFixed(1);
    $('#time b').textContent = rounded;
    seek.value = t;
    seek.setAttribute('aria-valuetext', rounded + ' 秒，' + caption[1]);
    $('#scrub').style.setProperty('--progress', t / duration * 100 + '%');
    for (const {item, from, to} of bars) {
      item.classList.toggle('now', t >= from && t < to);
    }
    if ($('#colorName').classList.contains('blue') !== switched) {
      $('#colorName').textContent = switched ? '蓝块' : '红块';
      $('#colorName').classList.toggle('blue', switched);
    }
    const lifted = t > (switched ? 6.95 : 5.1);
    $('#focusCube').setAttribute('transform', switched ? 'translate(943 793)' : 'translate(334 765)');
    $('#focusCube').style.opacity = lifted ? 0 : 1;
    $('.leader').style.opacity = t <= 1.25 ? 1 : 0;
    $('#motionPath').setAttribute('d', switched ?
      'M945 685 C904 552 720 558 667 684' : 'M334 664 C368 560 589 550 655 684');
    $('#motionPath').style.opacity = t < 1.5 || (switched && t < 4.9) ? 1 : 0;
  }

  function controls() {
    const playing = !movie.paused && !movie.ended;
    const label = playing ? '暂停演示' : movie.currentTime >= duration ? '重新播放' : movie.currentTime > 0 ? '继续播放' : '播放演示';
    $('#playDemo span').textContent = label;
    $('#timelinePlay').setAttribute('aria-label', label);
    all('#playDemo use, #timelinePlay use').forEach(icon => {
      icon.setAttribute('href', playing ? '#pause' : '#play');
    });
  }

  function frame() {
    update();
    if (!movie.paused && !movie.ended) raf = requestAnimationFrame(frame);
  }

  function play() {
    if (movie.currentTime >= duration) movie.currentTime = 0;
    movie.playbackRate = Number(rate.value);
    movie.play().catch(error => {
      if (error.name !== 'AbortError') $('#mediaError').hidden = false;
      controls();
    });
  }

  function toggle() {
    if (movie.paused) play();
    else movie.pause();
  }

  function selectMovie(next, t, start = false) {
    cancelAnimationFrame(raf);
    movie.pause();
    movie.hidden = true;
    movie = next;
    movie.currentTime = t;
    movie.hidden = false;
    drawLanes();
    update(t);
    if (start) play();
    controls();
  }

  for (const video of [stack, change]) {
    video.addEventListener('play', () => {
      if (movie !== video) return;
      cancelAnimationFrame(raf);
      controls();
      frame();
    });
    for (const event of ['pause', 'ended', 'seeked', 'loadedmetadata']) {
      video.addEventListener(event, () => {
        if (movie !== video) return;
        if (video.paused) cancelAnimationFrame(raf);
        update();
        controls();
      });
    }
    video.addEventListener('error', () => { $('#mediaError').hidden = false; });
  }
  $('#playDemo').addEventListener('click', toggle);
  $('#timelinePlay').addEventListener('click', toggle);
  $('#reset').addEventListener('click', () => selectMovie(stack, 0));
  $('#switchGoal').addEventListener('click', () => selectMovie(movie === stack ? change : stack, branch, true));
  rate.addEventListener('change', () => { movie.playbackRate = Number(rate.value); });
  function pauseAt(value) {
    movie.pause();
    movie.currentTime = value;
    update(value);
    controls();
  }
  function step(offset) {
    const captions = movie === change ? blueCaptions : redCaptions;
    const adjacent = captions[captions.indexOf(lastCaption) + offset];
    if (adjacent) pauseAt(adjacent[0]);
  }
  $('#previous').addEventListener('click', () => step(-1));
  $('#nextStep').addEventListener('click', () => step(1));
  seek.addEventListener('input', () => pauseAt(Number(seek.value)));
  drawLanes();
  new ResizeObserver(drawLanes).observe($('#scrub'));
  document.addEventListener('visibilitychange', () => { if (document.hidden) movie.pause(); });

  const lessons = [
    {
      q: '模型还没说完，为什么机械臂已经动了？',
      a: '原语模式下，解析器先把零碎的文本拼起来。收到换行后，它就能把一条完整指令送入队列。比如 CPU 示例里的「mo」还不能执行，拼成下面这一行后，机械臂就能开始移动。',
      nodes: [['暂存片段', 'mo'], ['补齐一行', 'move 0.46 -0.12 0.25'], ['下发动作', 'action.emit']],
      source: 'duplex_rua/parser.py', line: 232, time: 1.25
    },
    {
      q: '推理和运动同时进行，动作会乱序吗？',
      a: '运行时用一个任务接收模型输出，另一个任务执行动作。它们通过队列交接。抓取时就能收到放置指令，但执行器要等抓取成功才会放置。若抓取失败，同一批后续动作会被丢弃。',
      nodes: [['模型继续写', 'place_pixel …'], ['队列暂存', 'asyncio.Queue'], ['抓取完成后放置', 'action.result']],
      source: 'duplex_rua/runtime.py', line: 1045, time: 2.2
    },
    {
      q: '改抓蓝块，旧指令怎么办？',
      a: '新目标到达时，运行时先通知运动后端停止，再打断模型请求，取消旧任务。每个目标都有递增编号，迟到的旧输出会被忽略。UR5 控制器在下一控制周期保持实测位姿，保留夹爪指令，等新动作到来。',
      nodes: [['停止旧任务', 'goal.preempted'], ['创建新任务', 'epoch 1 → 2'], ['从当前位置出发', 'action.emit']],
      source: 'duplex_rua/runtime.py', line: 355, time: 3.5, switched: true
    },
    {
      q: '机械臂松手，就算成功了吗？',
      a: '快速模式先产生动作。模型说「完成」后，默认还要用新画面做一次反思，检查方块是否真的叠稳。若蓝块滑落，反思可以给出下一步计划，再交给快速模式执行。两种推理按需切换。',
      nodes: [['快速决策', 'FAST_ACTION'], ['检查结果', 'LOW_THINK_REFLECT'], ['完成或继续', 'task_completed']],
      source: 'duplex_rua/runtime.py', line: 1151, time: 11.2, switched: true
    },
    {
      q: '模型怎样知道机械臂已经走到了哪里？',
      a: '仿真控制线程持续采集桌前和腕部画面，并把它们与同一时刻的机器人状态配对。下一轮推理取用这些观测，无需让模型逐帧回答。方块的仿真真值用于评测和实验触发，不会作为答案交给模型。',
      nodes: [['两路画面', 'RGB × 2'], ['配对同期位姿', 'RuaFrameBundle'], ['更新下一步', 'FAST_ACTION']],
      source: 'isaac/rua/realtime_sim.py', line: 794, time: 4.4, switched: true
    }
  ];
  let lesson = 0;
  const modes = all('.modes button');
  function choose(index) {
    lesson = index;
    const info = lessons[index];
    modes.forEach((b,i) => b.setAttribute('aria-pressed', i === index));
    $('#question').textContent = info.q;
    $('#answer').textContent = info.a;
    const arrow = '<svg aria-hidden="true"><use href="#next"/></svg>';
    $('#example').innerHTML = '<div class="flow">' + info.nodes.map(([title, code]) =>
      '<div class="node"><strong>' + title + '</strong><code>' + code + '</code></div>'
    ).join(arrow) + '</div>';
    $('#source').href = 'https://github.com/zk-yue/DuplexRUA/blob/main/' + info.source + '#L' + info.line;
    $('#source span').textContent = info.source.split('/').at(-1) + ' · L' + info.line;
  }
  modes.forEach((button, i) => button.addEventListener('click', () => choose(i)));
  choose(0);
  $('#jump').addEventListener('click', () => {
    const info = lessons[lesson];
    selectMovie(info.switched ? change : stack, info.time);
    $('#playDemo').focus({preventScroll: true});
    $('#demo').scrollIntoView();
  });

  const experiments = [
    {
      title: $('#experimentTitle').textContent,
      body: $('#experimentBody').textContent,
      mode: $('#experimentMode').textContent,
      alt: $('#recording').alt, path: 'switch'
    },
    {
      title: '传送带一直在动，抓取点也要跟着变',
      body: '观察绿色方块沿传送带移动时，夹爪怎样靠近、抓起它，再把它放到标记区。模型上一次看到的位置，可能已经落在方块后面。',
      mode: '这里使用六自由度增量（delta）。每轮选一个位置和姿态修正量，新运动目标可以覆盖旧目标。夹爪开合与完成指令则要等运动到位。',
      alt: '传送带上，机械臂取走移动中的绿色方块，放入标记区', path: 'conveyor'
    }
  ];
  const tabs = all('.selector button');
  tabs.forEach((button, i) => button.addEventListener('click', () => {
    tabs.forEach((b, j) => b.setAttribute('aria-pressed', i === j));
    const info = experiments[i];
    $('#experimentTitle').textContent = info.title;
    $('#experimentBody').textContent = info.body;
    $('#experimentMode').textContent = info.mode;
    $('#recording').src = 'previews/' + info.path + '.webp';
    $('#recording').alt = info.alt;
  }));

  const links = all('nav a');
  function highlight() {
    const bottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
    const here = bottom ? links.at(-1) : links.filter(a => $(a.hash).getBoundingClientRect().top < 160).at(-1) || links[0];
    links.forEach(a => {
      if (a === here) a.setAttribute('aria-current', 'location');
      else a.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll', highlight, {passive: true});
  window.addEventListener('resize', highlight);
  highlight();
})();

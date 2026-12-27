/* English is the default, including on Chinese systems. Use the URL
 * to share a Chinese view without changing the default for other visits.
 * Keep the static copy in the HTML for offline use. */
(() => {
  'use strict';
  let language = 'en';
  const text = (en, zh) => language === 'zh' ? zh : en;
  window.guideI18n = {text};

  const buttons = document.querySelectorAll('[data-lang]');
  const translations = [];
  for (const [key, attribute] of [
    ['data-zh', null], ['data-zh-aria', 'aria-label'],
    ['data-zh-alt', 'alt'], ['data-zh-title', 'title'], ['data-zh-content', 'content']
  ]) {
    for (const element of document.querySelectorAll('[' + key + ']')) {
      const en = attribute ? element.getAttribute(attribute) : element.textContent;
      const zh = element.getAttribute(key);
      translations.push(() => {
        if (attribute) element.setAttribute(attribute, text(en, zh));
        else element.textContent = text(en, zh);
      });
    }
  }

  function setLanguage(next) {
    if (language === next) return;
    language = next;
    document.documentElement.lang = text('en', 'zh-CN');
    buttons.forEach(b => b.setAttribute('aria-pressed', b.dataset.lang === language));
    translations.forEach(render => render());
    document.dispatchEvent(new Event('guide:language'));
  }

  function readLanguage() {
    const lang = new URLSearchParams(location.search).get('lang');
    setLanguage(/^zh(-cn)?$/i.test(lang) ? 'zh' : 'en');
  }
  for (const button of buttons) {
    button.addEventListener('click', () => {
      if (button.dataset.lang === language) return;
      setLanguage(button.dataset.lang);
      // Keep mode, section and other parameters intact when sharing the URL.
      if (location.protocol === 'file:') return;
      const url = new URL(location.href);
      if (language === 'zh') url.searchParams.set('lang', 'zh');
      else url.searchParams.delete('lang');
      history.replaceState(history.state, '', url);
    });
  }
  if (location.protocol !== 'file:') window.addEventListener('popstate', readLanguage);
  readLanguage();
})();

/* Each movie is an illustration, with a shared approach and a branch at 3.5 s. */
(() => {
  'use strict';
  const { text } = window.guideI18n;
  const $ = selector => document.querySelector(selector);
  const all = selector => [...document.querySelectorAll(selector)];
  const duration = 12;
  const branch = 3.5;
  const seek = $('#seek');
  const rate = $('#rate');
  const stack = $('#stack');
  const change = $('#change');
  let movie = stack;
  let control = 'primitive';
  const modeButtons = all('[data-mode]');
  const primitiveIntro = $('#modeIntro').textContent;
  const note = $('.timeline-note span');
  const defaultNote = note.textContent;
  let raf = 0;
  let lastCaption;
  let bars = [];
  function makeTimeline() {
    const redPlan = [
      [0, 1.25, text('Plan pick', '规划抓取'), text('Pick', '抓取')],
      [1.25, 3.5, text('Plan placement', '生成放置指令'), text('Place', '放置')]
    ];
    const verification = [10.87, 12, text('Visual check', '视觉复核'), text('Check', '复核')];
    const redMotion = [
      [1.25, 3.5, text('Reach for red', '接近红块'), text('Reach', '接近')],
      [3.5, 5.1, text('Lower and grasp', '下探夹取'), text('Grasp', '夹取')],
      [5.1, 6.6, text('Lift', '抬升'), text('Lift', '抬')],
      [6.6, 8.35, text('Move over green', '移到绿块上方'), text('Move', '移动')],
      [8.35, 10.87, text('Place and retract', '放下并撤离'), text('Place', '放下')]
    ];
    const blueMotion = [
      redMotion[0], [3.5, 4.38, text('Hold', '保持'), text('Hold', '停')],
      [4.38, 5.76, text('Turn to blue', '转向蓝块'), text('Turn', '转向')],
      [5.76, 6.95, text('Lower and grasp', '下探夹取'), text('Grasp', '夹取')],
      [6.95, 8.03, text('Lift', '抬升'), text('Lift', '抬')],
      [8.03, 8.86, text('Move', '平移'), text('Move', '移')],
      [8.86, 10.87, text('Place and retract', '放下并撤离'), text('Place', '放下')]
    ];
    const bluePlan = [
      ...redPlan, [3.5, 4.38, text('Replan', '重规划'), text('Plan', '重算')],
      [4.38, 6.6, text('Plan placement', '生成放置指令'), text('Place', '放置')], verification
    ];
    const startCaptions = [
      [0, text('Receive the goal', '接收任务'), text(
        'The model uses the camera views, arm pose and your instruction to plan how to pick up the red cube.',
        '先看红块和绿块的位置。模型拿到画面、机械臂位姿和你的指令，开始生成抓取动作。'
      )],
      [1.25, text('Plan in motion', '边想边动'), text(
        'The arm moves as soon as the pick command is complete. Where the bars overlap, the model is still writing the place command.',
        '第一行抓取指令已完整，机械臂立刻出发。看上面重叠的两条色带，此时模型还在生成放置指令。'
      )]
    ];
    const endCaptions = [
      [9.58, text('Release', '松开夹爪'), text(
        'The cube rests on green. The gripper opens and retracts so the cameras can see the stack.',
        '方块已经落在绿块上。夹爪松开，再向上撤离，让相机看清堆叠结果。'
      )],
      [10.87, text('Visual check', '视觉复核'), text(
        'The model checks the stack using new images. If a cube has slipped, the agent can plan a correction on the next turn.',
        '动作执行完毕，模型用新画面核对目标。若方块滑落，下一轮可以根据检查结果重新规划。'
      )],
      [12, text('Task complete', '任务完成'), text(
        'The visual check confirms the stack. Drag the timeline to review the steps or try switching goals.',
        '本次示意中，复核确认方块已经叠好。拖动时间轴回看，或试试另一条抓取路径。'
      )]
    ];
    const redCaptions = [
      ...startCaptions,
      [3.5, text('Grasp red', '执行抓取'), text(
        'The place command is already in the queue. First, the arm aligns with red, lowers the gripper and closes it.',
        '放置指令已经在队列里等待。机械臂先对准红块，下探并合拢夹爪，同一批动作依次执行。'
      )],
      [5.1, text('Lift red', '抬起红块'), text(
        'The arm lifts the red cube off the table. The executor waits for the pick to succeed before starting the place command.',
        '机械臂先把红块抬离桌面。抓取动作成功后，执行器才会取出下一条放置指令。'
      )],
      [6.6, text('Place on green', '执行放置'), text(
        'The arm follows the queued place command, carrying red over green. The cameras keep capturing images as it moves.',
        '执行器取出已经生成的放置指令，带着红块移到绿块上方。相机在运动中持续采集画面。'
      )],
      ...endCaptions
    ];
    const blueCaptions = [
      ...startCaptions,
      [3.5, text('Preempt the task', '实时抢占'), text(
        'You switch to blue. The runtime stops the old action and cancels the model request. The controller holds the pose and gripper command.',
        '新指令改抓蓝块。运行时请求停止旧动作，打断原模型请求，取消旧任务。控制器暂时保持当前位置和夹爪指令。'
      )],
      [4.38, text('Turn to blue', '从原位转向'), text(
        'The model sees the new view and sends a pick command for blue. The arm moves directly from above red to blue.',
        '根据新的观测，模型给出抓蓝块的第一条动作。机械臂直接从红块上方转向蓝块，无需先回到起点。'
      )],
      [5.76, text('Grasp blue', '执行新任务'), text(
        'The gripper closes on blue. The new goal has its own ID, so the runtime can discard late commands for red.',
        '夹爪对准蓝块并闭合。新任务有独立的编号，旧任务迟到的模型输出会被丢弃。'
      )],
      [6.95, text('Lift blue', '抬起蓝块'), text(
        'The arm lifts the blue cube off the table. The place command is already waiting in the queue.',
        '控制器把蓝块抬离桌面。模型先前生成的放置指令已在队列中等待。'
      )],
      [8.03, text('Place on green', '执行放置'), text(
        'With blue in its grasp, the arm moves over green and slowly lowers the cube. Both cameras keep recording.',
        '抓取成功后，机械臂把蓝块移到绿块上方，再缓慢下降。两路相机持续记录画面。'
      )],
      ...endCaptions
    ];

    // The two explanations share the same geometry and clock so the reader
    // can hold a pose constant. The actual model turns are in replay.js.
    const deltaApproach = [
      [0, text('Choose a direction', '确定方向'), text(
        'Each move_delta gives one step. The first three values shift X, Y and Z in meters. The last three adjust roll, pitch and yaw in degrees.',
        '第一轮只决定末端朝哪里移动。move_delta 的前 3 个数是 XYZ 位移（米），后 3 个是滚转、俯仰和偏航增量（度）。'
      )],
      [1.25, text('Observe in motion', '边走边看'), text(
        'As the arm moves, the model receives a new image and the pose at capture time. It can already calculate the next correction.',
        '机械臂开始移动，模型又拿到一帧画面和同期位姿。它可以趁机械臂还在移动时计算下一次修正。'
      )],
      [2.35, text('Update the target', '更新目标'), text(
        'A new move_delta can replace a target in mid-motion. The model takes smaller steps as the gripper gets closer to the same cube.',
        '新的 move_delta 可以替换尚未到达的移动目标。靠近物块后缩短步长，同一任务内的修正无需切换目标物。'
      )]
    ];
    const deltaRelease = [
      [9.58, text('Release in position', '到位再松开'), text(
        'The arm must reach its target before a separate grip open command can run. If needed, the model sends a correction first.',
        '确认末端到位后，执行单独一轮的 grip open。若上一步没有到位，先发移动指令修正。'
      )],
      [9.97, text('Retract and check', '撤离再检查'), text(
        'The model uses a fresh image to move the gripper up. The final move must finish before done can trigger a visual check.',
        '模型根据新画面给出向上的位移。done 也会等最后一次移动到位，随后再用图像核验。'
      )],
      ...endCaptions.slice(1)
    ];
    const redDelta = [
      ...deltaApproach,
      [3.5, text('Lower in steps', '逐步下降'), text(
        'The wrist view helps the model align the gripper with red. It lowers the gripper one step per turn, taking smaller steps near the cube.',
        '观察腕部画面，确认夹爪对准红块。每一轮只给出一个增量，越接近抓取高度，下降幅度越小。'
      )],
      [4.65, text('Grasp in position', '到位再抓'), text(
        'The model sends grip grasp on its own turn. The controller waits for the arm to reach the latest target before closing the gripper.',
        'grip grasp 单独占一轮。即便模型已发出夹紧请求，控制器也要先确认最后一次移动到位。'
      )],
      [5.1, text('Lift', '向上抬起'), text(
        'The model checks the gripper and cube, then requests a positive Z step. Grasping, lifting and moving across take separate decisions.',
        '观察夹爪和物块，再给出向上的 Z 轴增量。抓取、抬升、平移分别决策。'
      )],
      [6.6, text('Align over green', '横向对准'), text(
        'The model keeps locating green in the camera views and updates the horizontal target as the arm moves.',
        '模型继续用画面判断绿块的位置，反复更新平移目标。'
      )],
      [8.35, text('Adjust height', '调整高度'), text(
        'Once aligned, the arm descends in steps. Each new observation tells the model how far to lower the gripper next.',
        '对齐后再逐步降低高度。模型根据每次观测决定还要下降多少。'
      )],
      ...deltaRelease
    ];
    const blueDelta = [
      ...deltaApproach,
      [3.5, text('Preempt the task', '实时抢占'), text(
        'You switch to blue. The runtime interrupts inference and motion, assigns a new goal ID and discards old corrections.',
        '用户改抓蓝块。运行时中断当前推理和动作，给新任务分配新编号。之前任务的修正量不再生效。'
      )],
      [4.38, text('Turn to blue', '从原位转向'), text(
        'The model uses a fresh image to choose a step toward blue. Every new observation gives it a chance to adjust the target.',
        '用新画面估算蓝块的方向，给出下一段位移。后续每次观测都可以修正移动目标。'
      )],
      [5.76, text('Align over blue', '对准蓝块'), text(
        'Blue is under the gripper. The model checks the wrist view and lowers the gripper along Z over several turns.',
        '蓝块进入夹爪下方。模型检查腕部画面，分几轮降低 Z 轴高度。'
      )],
      [6.62, text('Grasp in position', '到位再抓'), text(
        'The model sends grip grasp in a separate turn. The controller closes the gripper only after the last move succeeds.',
        '模型单独发出 grip grasp。只有最后一次移动成功到位，控制器才闭合夹爪。'
      )],
      [6.95, text('Lift', '向上抬起'), text(
        'Once the gripper closes, the model checks the cube and gripper positions to choose an upward step along Z.',
        '夹爪闭合后，再根据物块和末端状态给出向上的 Z 轴增量。'
      )],
      [8.03, text('Align over green', '横向对准'), text(
        'The model tracks green and adjusts the horizontal step. A new target can take over before the arm reaches the previous one.',
        '继续观察绿块，调整横向位移。新的移动目标可以在旧目标到达前接管运动。'
      )],
      [8.86, text('Adjust height', '调整高度'), text(
        'The model compares the positions of both cubes and gradually lowers blue onto green before release.',
        '观察两块的相对位置，逐步下放蓝块，准备松开夹爪。'
      )],
      ...deltaRelease
    ];
    return {redPlan, bluePlan, verification, redMotion, blueMotion, redCaptions, blueCaptions, redDelta, blueDelta};
  }
  let timeline = makeTimeline();

  function currentCaptions() {
    const {redDelta, blueDelta, redCaptions, blueCaptions} = timeline;
    if (control === 'delta') return movie === change ? blueDelta : redDelta;
    return movie === change ? blueCaptions : redCaptions;
  }

  // One band per illustrative model update. Each label is the decision
  // produced by that turn, so motion follows the end of its band.
  function deltaPlan(alt) {
    const {verification} = timeline;
    const adjust = text('Adjust', '修正');
    const align = text('Align', '对准');
    const lower = text('Down', '下降');
    const fine = text('Fine', '微调');
    const grip = text('Grip', '夹紧');
    const lift = text('Lift', '抬升');
    const move = text('Move', '平移');
    const targets = [
      [1.25, text('Reach', '接近')], [2.35, adjust], [3.5, align],
      ...(alt
        ? [[4.38, text('Turn', '转向')], [5.1, adjust], [5.76, lower], [6.15, fine],
           [6.62, grip], [7.03, lift], [8.03, move], [8.86, lower]]
        : [[4.1, fine], [4.65, grip], [5.18, lift], [5.9, lift],
           [6.6, move], [7.45, align], [8.35, lower]]),
      [9.2, fine], [9.58, text('Open', '松开')], [9.97, text('Up', '撤离')], [10.87, text('Done', '完成')]
    ];
    const bands = targets.map(([end, label], i) => [i ? targets[i-1][0] : 0, end, label, label]);
    // On narrow screens group the decisions by stage, retaining the count.
    if ($('#scrub').clientWidth < 530) {
      const grasp = text('Grasp', '夹取');
      const transfer = text('Move', '转移');
      const place = [bands.length, text('Place', '放下')];
      const stages = alt
        ? [[3, align], [6, text('Turn', '转向')], [8, grasp], [11, transfer], place]
        : [[3, align], [5, grasp], [7, lift], [10, transfer], place];
      let start = 0;
      const groups = stages.map(([stop, title]) => {
        const count = '×' + (stop - start);
        const row = [bands[start][0], bands[stop - 1][1], title + ' ' + count, count];
        start = stop;
        return row;
      });
      return [...groups, verification];
    }
    return [...bands, verification];
  }

  for (let t = 0; t <= duration; t += 2) {
    const tick = document.createElement('span');
    tick.style.left = (t / duration * 100) + '%';
    tick.textContent = t + 's';
    $('#ruler').append(tick);
  }

  // Measure the actual font so narrow bands can use a short label or an icon.
  const measure = document.createElement('canvas').getContext('2d');
  function makeLane(container, items) {
    container.replaceChildren();
    const width = container.clientWidth;
    for (const [from, to, label, short] of items) {
      const item = document.createElement('span');
      const portion = (to - from) / duration;
      item.style.left = (from / duration * 100) + '%';
      item.style.width = 'calc(' + (portion * 100) + '% - 2px)';
      const px = width * portion;
      const fits = value => measure.measureText(value).width + 6 <= px;
      item.textContent = fits(label) ? label : fits(short) ? short : '';
      if (!item.textContent && px >= 16) {
        const icon = from === timeline.verification[0] ? 'eye' : 'wave';
        item.innerHTML = '<svg aria-hidden="true"><use href="#' + icon + '"/></svg>';
      }
      item.setAttribute('aria-label', text(`${from} to ${to} seconds, `, `${from} 至 ${to} 秒，`) + label);
      container.append(item);
      bars.push({item, from, to});
    }
  }

  // Group adjacent physical motions when the screen cannot fit every label.
  function compactLanes(alt) {
    const {verification} = timeline;
    const plan = alt
      ? [[0,3.5,text('Pick red', '规划红块')], [3.5,6.6,text('Pick blue', '改抓蓝块')]]
      : [[0,1.25,text('Pick', '抓取')], [1.25,3.5,text('Place', '放置')]];
    const motion = alt
      ? [[1.25,3.5,text('Reach', '接近')], [3.5,5.76,text('Turn', '转向')], [5.76,8.03,text('Grasp', '夹取')], [8.03,10.87,text('Place', '放下')]]
      : [[1.25,3.5,text('Reach', '接近')], [3.5,6.6,text('Lift', '抓起')], [6.6,10.87,text('Place', '放到绿块上')]];
    const labels = ([from, to, label]) => [from, to, label, text(label, label.slice(0, 2))];
    makeLane($('#inferenceLane'), control === 'delta' ? deltaPlan(alt) : [...plan.map(labels), verification]);
    makeLane($('#motion'), motion.map(labels));
  }

  function drawLanes() {
    const {redPlan, bluePlan, verification, redMotion, blueMotion} = timeline;
    const style = getComputedStyle($('.frames'));
    measure.font = style.fontWeight + ' ' + style.fontSize + ' ' + style.fontFamily;
    const alt = movie === change;
    bars = [];
    note.textContent = control === 'delta' && $('#scrub').clientWidth < 530
      ? text(
          'Each orange ×N marks N decisions in that stage. Both modes share this animation.',
          '橙色 ×N 表示这一段包含 N 轮决策。两种模式共用示意动画。'
        )
      : text(defaultNote, '切换模式，比较同一时刻的决策。两种模式共用示意动画，时间和指令仅供讲解。');
    if ($('#scrub').clientWidth < 365) {
      compactLanes(alt);
    } else {
      const plan = alt ? bluePlan : [...redPlan, verification];
      makeLane($('#inferenceLane'), control === 'delta' ? deltaPlan(alt) : plan);
      makeLane($('#motion'), alt ? blueMotion : redMotion);
    }
    $('#branchMark').hidden = !alt;
    $('#switchGoal span').textContent = alt ? text('Original goal', '看原任务') : text('Switch goal', '中途换目标');
    $('#switchGoal').setAttribute('aria-label', alt
      ? text('Original goal, continue picking up red', '看原任务，继续抓红块')
      : text('Switch goal to blue at 3.5 seconds', '中途换目标，跳到第 3.5 秒改抓蓝块'));
    update();
  }

  function update(time = movie.currentTime) {
    const t = Math.min(duration, Math.max(0, time));
    const alt = movie === change;
    const switched = alt && t >= branch;
    const captions = currentCaptions();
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
    seek.setAttribute('aria-valuetext', rounded + text(' seconds, ', ' 秒，') + caption[1]);
    $('#scrub').style.setProperty('--progress', t / duration * 100 + '%');
    for (const {item, from, to} of bars) {
      item.classList.toggle('now', t >= from && t < to);
    }
    const color = switched ? text('blue', '蓝块') : text('red', '红块');
    if ($('#colorName').textContent !== color) {
      $('#colorName').textContent = color;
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
    const label = playing ? text('Pause', '暂停演示') :
      movie.currentTime >= duration ? text('Replay', '重新播放') :
      movie.currentTime > 0 ? text('Resume', '继续播放') : text('Play demo', '播放演示');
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
    const captions = currentCaptions();
    const adjacent = captions[captions.indexOf(lastCaption) + offset];
    if (adjacent) pauseAt(adjacent[0]);
  }
  $('#previous').addEventListener('click', () => step(-1));
  $('#nextStep').addEventListener('click', () => step(1));
  seek.addEventListener('input', () => pauseAt(Number(seek.value)));
  new ResizeObserver(drawLanes).observe($('#scrub'));
  document.addEventListener('visibilitychange', () => { if (document.hidden) movie.pause(); });

  function makeLessons() {
    const primitiveLessons = [
      {
        q: text(
          'How can the arm move while the model is still generating text?',
          '模型还没说完，为什么机械臂已经动了？'
        ),
        a: text(
          'In primitive mode, the parser collects text fragments and queues each complete command as soon as it sees a newline. In the CPU demo, “mo” alone does nothing. Once the line below is complete, the arm can start moving.',
          '原语模式下，解析器先把零碎的文本拼起来。收到换行后，它就能把一条完整指令送入队列。比如 CPU 示例里的「mo」还不能执行，拼成下面这一行后，机械臂就能开始移动。'
        ),
        nodes: [
          [text('Buffer text', '暂存片段'), 'mo'],
          [text('Complete the line', '补齐一行'), 'move 0.46 -0.12 0.25'],
          [text('Send action', '下发动作'), 'action.emit']
        ],
        source: 'duplex_rua/parser.py', line: 239, time: 1.25
      },
      {
        q: text(
          'What keeps actions in order while the model plans ahead?',
          '推理和运动同时进行，动作会乱序吗？'
        ),
        a: text(
          'One task reads the model output and another executes actions. A queue connects them. The model can send a place command during a grasp, but the executor waits for the grasp to succeed. If it fails, the executor discards the rest of the batch.',
          '运行时用一个任务接收模型输出，另一个任务执行动作。它们通过队列交接。抓取时就能收到放置指令，但执行器要等抓取成功才会放置。若抓取失败，同一批后续动作会被丢弃。'
        ),
        nodes: [
          [text('Plan placement', '模型继续写'), 'place_pixel …'],
          [text('Queue command', '队列暂存'), 'asyncio.Queue'],
          [text('Place after grasp', '抓取完成后放置'), 'action.result']
        ],
        source: 'duplex_rua/runtime.py', line: 1597, time: 2.2
      },
      {
        q: text(
          'What happens to the old commands when you switch to blue?',
          '改抓蓝块，旧指令怎么办？'
        ),
        a: text(
          'The runtime asks the arm to stop, interrupts the model request and cancels the old task. Each goal gets a new sequence number so the runtime can ignore late replies. On the next control cycle, the UR5 holds its measured pose and keeps the gripper command until a new action arrives.',
          '新目标到达时，运行时先通知运动后端停止，再打断模型请求，取消旧任务。每个目标都有递增编号，迟到的旧输出会被忽略。UR5 控制器在下一控制周期保持实测位姿，保留夹爪指令，等新动作到来。'
        ),
        nodes: [
          [text('Stop old task', '停止旧任务'), 'goal.preempted'],
          [text('Start new task', '创建新任务'), 'epoch 1 → 2'],
          [text('Move from here', '从当前位置出发'), 'action.emit']
        ],
        source: 'duplex_rua/runtime.py', line: 453, time: 3.5, switched: true
      },
      {
        q: text(
          'Does the arm have to wait for the planner?',
          '机械臂要等慢层想完才能动吗？'
        ),
        a: text(
          'The fast controller acts on fresh views while a separate session checks the scene. In Isaac Lab, this planner runs by default. It can flag a slipping cube without delaying the next move. After “done,” a separate visual check decides whether the task needs another attempt.',
          '快层根据最新画面下达动作，慢层在独立会话中分析场景。Isaac 启动器默认开启慢层，它可以提醒快层方块正在滑落。快层无需等建议返回。模型说「完成」后，还会单独用新画面复核，决定是否重试。'
        ),
        nodes: [
          [text('Share advice', '慢层提供建议'), 'planner.updated'],
          [text('Choose action', '快层决定动作'), 'FAST_ACTION'],
          [text('Verify after done', '完成后单独复核'), 'LOW_THINK_REFLECT']
        ],
        source: 'duplex_rua/runtime.py', line: 1164, time: 11.2, switched: true
      },
      {
        q: text(
          'How does the model track the arm as it moves?',
          '模型怎样知道机械臂已经走到了哪里？'
        ),
        a: text(
          'The simulator continuously pairs front and wrist camera images with the robot state at capture time. Each model turn can use a fresh observation without processing every frame. Only evaluation and experiment triggers use the true cube positions. The model never sees those coordinates.',
          '仿真控制线程持续采集桌前和腕部画面，并把它们与同一时刻的机器人状态配对。下一轮推理取用这些观测，无需让模型逐帧回答。方块的仿真真值用于评测和实验触发，不会作为答案交给模型。'
        ),
        nodes: [
          [text('Two views', '两路画面'), 'RGB × 2'],
          [text('Match pose', '配对同期位姿'), 'RuaFrameBundle'],
          [text('Plan next step', '更新下一步'), 'FAST_ACTION']
        ],
        source: 'isaac/rua/realtime_sim.py', line: 875, time: 4.4, switched: true
      }
    ];
    const deltaLessons = [
      {
        q: text(
          'How can the arm move continuously one step at a time?',
          '一轮只决定一步，机械臂为什么还能连续运动？'
        ),
        a: text(
          'Delta mode waits for the full response and selects one action per turn. While the arm moves toward its target, the model can already use a new frame to plan the next correction. This command requests 6 cm of travel along the Y axis.',
          '增量模式等这一轮文本收完，再选一条动作。控制器向目标移动时，模型已经可以读取下一帧，判断还要往哪个方向调整。下例是一条沿 Y 轴移动 6 厘米的指令。'
        ),
        nodes: [
          [text('Observe', '观测'), 'RGB + pose'],
          [text('Choose one move', '本轮指令'), 'move_delta 0 0.06 0 0 0 0'],
          [text('Update target', '更新目标'), 'action.emit']
        ],
        source: 'duplex_rua/runtime.py', line: 1912, time: 1.25
      },
      {
        q: text(
          'Which pose is the starting point for a delta?',
          '新的位移量该从哪里算？'
        ),
        a: text(
          'Use the pose at image capture. If Y was 4 cm and the model requests +10 cm, the target is 14 cm before any step limits. Even if the arm reaches 6 cm during inference, the target stays at 14 cm. If the arm has already passed the target, the controller holds its current position on that axis.',
          '从拍照时的位姿算。比如拍照时 Y 是 4 厘米，模型给出 +10 厘米，未触发限幅时，目标就是 14 厘米。推理期间即使已经走到 6 厘米，目标仍然是 14 厘米。如果已经沿这个方向超过目标，控制器会保持该轴当前位置。'
        ),
        nodes: [
          [text('At capture', '拍照时'), 'Y = 4 cm'],
          [text('Model output', '推理结果'), 'ΔY = +10 cm'],
          [text('Target', '目标'), 'Y = 14 cm']
        ],
        source: 'duplex_rua/delta.py', line: 186, time: 2.35
      },
      ...primitiveLessons.slice(2)
    ];
    return {primitive: primitiveLessons, delta: deltaLessons};
  }
  let lessons = makeLessons();
  let lesson = 0;
  const modes = all('.modes button');
  function choose(index) {
    lesson = index;
    const info = lessons[control][index];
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
  function renderControl() {
    modeButtons.forEach(button => button.setAttribute('aria-pressed', button.dataset.mode === control));
    $('#modeIntro').textContent = control === 'primitive'
      ? text(primitiveIntro, '在原语模式下，Agent 规划抓什么、放哪里。机械臂已经伸向红块，模型还在生成放置指令，你也能中途改抓蓝块。')
      : text(
          'In delta mode, the agent chooses one step per turn. While the arm moves, the model can use a new camera view to adjust the direction and size of the next step.',
          '在增量模式下，Agent 每轮只决定下一步怎么动。机械臂还在移动，模型就能看新画面、改方向、调步长。'
        );
    $('#actionLesson').textContent = control === 'primitive' ? text('Streaming inference', '流式推理') : text('One step per turn', '逐轮决策');
    drawLanes();
    choose(lesson);
    controls();
  }
  modeButtons.forEach(button => button.addEventListener('click', () => {
    if (control === button.dataset.mode) return;
    control = button.dataset.mode;
    movie.pause();
    renderControl();
  }));
  if (new URLSearchParams(location.search).get('mode') === 'delta') control = 'delta';
  renderControl();
  document.addEventListener('guide:language', () => {
    timeline = makeTimeline();
    lessons = makeLessons();
    renderControl();
    highlight();
  });
  $('#jump').addEventListener('click', () => {
    const info = lessons[control][lesson];
    selectMovie(info.switched ? change : stack, info.time);
    $('#playDemo').focus({preventScroll: true});
    $('#demo').scrollIntoView();
  });

  $('#toRecording').addEventListener('click', () => {
    movie.pause();
    document.querySelector('[data-clip="' + control + '"]').click();
  });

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

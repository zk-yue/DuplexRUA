/* Isaac Lab replays. Simulation seconds and actions come from the recorded
 * model updates. Numeric padding, speech and the free text after done are
 * omitted. A pair of primitive lines belongs to a single streamed turn. */
(() => {
  'use strict';
  const { text } = window.guideI18n;
  const traces = {
    primitive: [
      [0.57, "pick_pixel 230 281 plane=top\nplace_pixel 327 281 plane=top"],
      [1.17, "switch"],
      [1.73, "pick_pixel 423 281 plane=top\nplace_pixel 327 281 plane=top"],
      [8.47, "done"],
      [9.43, "verified"]
    ],
    delta: [
      [0.67, "move_delta 0 -0.060 -0.100 0 0 0"],
      [1.2, "move_delta 0 -0.060 -0.100 0 0 0"],
      [1.67, "move_delta 0 -0.060 -0.080 0 0 0"],
      [1.77, "switch"],
      [2.4, "move_delta 0 +0.110 0 0 0 0"],
      [2.83, "move_delta 0 +0.110 0 0 0 0"],
      [3.27, "move_delta 0 +0.110 0 0 0 0"],
      [3.83, "move_delta 0 +0.110 0 0 0 0"],
      [4.17, "move_delta 0 +0.110 0 0 0 0"],
      [4.8, "move_delta 0 +0.060 0 0 0 0"],
      [5.5, "move_delta 0 0 -0.060 0 0 0"],
      [6.03, "move_delta 0 0 -0.060 0 0 0"],
      [6.77, "move_delta 0 0 -0.060 0 0 0"],
      [7.2, "move_delta 0 0 -0.060 0 0 0"],
      [7.8, "move_delta 0 0 -0.030 0 0 0"],
      [8.37, "grip grasp"],
      [9.77, "move_delta 0 0 +0.110 0 0 0"],
      [10.37, "move_delta 0 0 +0.110 0 0 0"],
      [10.93, "move_delta 0 0 +0.080 0 0 0"],
      [11.63, "move_delta 0 -0.110 0 0 0 0"],
      [12.17, "move_delta 0 -0.110 0 0 0 0"],
      [12.7, "move_delta 0 -0.060 0 0 0 0"],
      [13.2, "move_delta 0 -0.030 0 0 0 0"],
      [13.7, "move_delta 0 -0.020 0 0 0 0"],
      [14.33, "move_delta 0 0 -0.050 0 0 0"],
      [15.13, "move_delta 0 0 -0.050 0 0 0"],
      [15.63, "move_delta 0 0 -0.025 0 0 0"],
      [16.27, "move_delta 0 0 -0.025 0 0 0"],
      [16.77, "grip open"],
      [18, "move_delta 0 0 +0.100 0 0 0"],
      [18.47, "move_delta 0 0 +0.100 0 0 0"],
      [18.93, "move_delta 0 0 +0.080 0 0 0"],
      [19.53, "done"],
      [20.97, "verified"]
    ],
    conveyor: [
      [0.8, "move_delta -0.030 -0.060 -0.100 0 0 0"],
      [1.3, "move_delta -0.030 -0.060 -0.100 0 0 0"],
      [2.03, "move_delta 0 -0.045 -0.100 0 0 0"],
      [2.5, "move_delta 0 -0.030 -0.075 0 0 0"],
      [3.07, "move_delta 0 +0.015 -0.030 0 0 0"],
      [3.43, "grip grasp"],
      [4.5, "move_delta 0 0 +0.110 0 0 0"],
      [4.8, "move_delta 0 0 +0.110 0 0 0"],
      [5.13, "move_delta +0.060 +0.080 +0.080 0 0 0"],
      [5.53, "move_delta +0.100 +0.085 +0.020 0 0 0"],
      [5.97, "move_delta +0.120 +0.060 0 0 0 0"],
      [6.4, "move_delta +0.090 0 0 0 0 0"],
      [6.93, "move_delta +0.045 0 -0.060 0 0 0"],
      [7.4, "move_delta 0 0 -0.100 0 0 0"],
      [8, "move_delta 0 0 -0.090 0 0 0"],
      [8.47, "move_delta 0 0 -0.045 0 0 0"],
      [9.23, "grip open"],
      [10.37, "move_delta 0 0 +0.120 0 0 0"],
      [10.7, "move_delta 0 0 +0.120 0 0 0"],
      [11.37, "move_delta 0 0 +0.120 0 0 0"],
      [11.9, "done"],
      [13.1, "verified"]
    ]
  };

  const clips = {
    primitive: {
      title: ['Plan both actions in one turn', '一轮规划抓取和放置'],
      body: [
        'The model sends pixel coordinates for picking and placing. Once the first line arrives, the controller can approach, lower the gripper, grasp the cube and lift it. If the grasp fails, the controller discards the queued place command.',
        '模型给出两个像素位置。第一行完整时，控制器就可以接近、下降、夹取并抬升。第二行等抓取成功才执行。若抓取失败，排队的放置指令会被丢弃。'
      ],
      cues: [
        [1.17, 'Switch to blue before the gripper closes', '夹爪闭合前改抓蓝块'],
        [1.73, 'Send both pick and place commands', '同一轮给出抓取与放置'],
        [8.47, 'Report completion on turn 2', '第 2 轮报告完成'],
        [9.43, 'Check the stack in a new frame', '用新画面复核堆叠结果']
      ]
    },
    delta: {
      title: ['Observe and adjust at each turn', '每轮看一眼，调整下一步'],
      body: [
        'The 29 turns after the switch include 26 moves, two gripper commands and one “done” command. A new move can replace one in progress. The arm must reach its latest target before the gripper acts or the model reports completion.',
        '换目标后的 29 轮中有 26 次移动、两次夹爪指令和一次完成指令。移动目标可以被下一轮覆盖，开合夹爪和报告完成则要等最近一次移动到位。'
      ],
      cues: [
        [1.77, 'Switch to the blue cube', '改抓蓝块'],
        [2.40, 'Move +11 cm along Y toward blue', '转向蓝块，Y 轴调整 +11 cm'],
        [4.80, 'Reduce the correction to +6 cm', '接近后，调整量缩到 +6 cm'],
        [8.37, 'Close the gripper once aligned', '对准并到位后夹紧'],
        [16.77, 'Release blue onto green', '放到绿块上，松开夹爪']
      ]
    },
    conveyor: {
      title: ['How does the arm catch a moving cube?', '物块还在移动，怎样追上它？'],
      body: [
        'Watch the green cube in the wrist camera. As the gripper descends, the model changes the Y correction from −3 cm to +1.5 cm. The arm reverses direction along Y while tracking the same cube.',
        '看腕部画面里的绿块。夹爪下降时，模型把 Y 轴修正量从 −3 cm 改为 +1.5 cm，改变横向移动方向。同一个抓取目标保持不变，更新的是下一段运动。'
      ],
      cues: [
        [2.50, 'Descend and move −3 cm along Y', '继续下降，Y 轴调整 −3 cm'],
        [3.07, 'Reverse direction with a +1.5 cm move', '反向修正 +1.5 cm'],
        [3.43, 'Grasp the moving green cube', '夹取移动中的绿块'],
        [9.23, 'Release it in the marked zone', '在标记区释放绿块']
      ]
    }
  };

  const video = document.getElementById('recording');
  const tabs = [...document.querySelectorAll('#recordingTabs button')];
  const cueList = document.getElementById('cueList');
  const seek = document.getElementById('clipSeek');
  const play = document.getElementById('runClip');
  const clock = document.getElementById('clipClock');
  const full = document.getElementById('expandClip');
  const camera = video.closest('.camera');
  let activeClip;
  let updates;
  let lastUpdate;
  function sync() {
    // Times in the run reports are rounded to hundredths of a second.
    const t = Math.round(video.currentTime * 100) / 100;
    const ready = Number.isFinite(video.duration);
    seek.disabled = !ready;
    seek.max = ready ? video.duration : 1;
    seek.value = t;
    clock.textContent = ready ? t.toFixed(1) + ' / ' + video.duration.toFixed(1) + ' s' : '';
    const update = updates.filter(entry => entry.time <= t).at(-1);
    if (update === lastUpdate) return;
    lastUpdate = update;
    document.getElementById('recordEvent').textContent = update.label;
    document.getElementById('recordTime').textContent = update.time.toFixed(2) + ' s';
    document.getElementById('recordCode').textContent = update.code;
    for (const cue of cueList.children) {
      if (Number(cue.dataset.time) === update.time) cue.setAttribute('aria-current','true');
      else cue.removeAttribute('aria-current');
    }
  }

  function readTrace(name) {
    let turn = 0;
    const goal = name === 'conveyor'
      ? text('Place the green cube in the marked zone', '把绿块放进标记区')
      : text('Stack the red cube on the green cube', '把红块叠到绿块上');
    const events = [{time: 0, label: text('Initial goal', '初始任务'), code: goal}];
    for (const [time, code] of traces[name]) {
      if (code === 'switch') {
        turn = 0;
        events.push({time, label: text('Goal switch', '任务切换'), code: text('Stack the blue cube on the green cube instead', '改成把蓝块叠到绿块上')});
      } else if (code === 'verified') {
        events.push({time, label: text('Visual check', '视觉复核'), code: text('New images confirm the task is complete', '画面确认任务完成')});
      } else {
        turn++;
        events.push({time, label: text(`Model output · Turn ${turn}`, `模型输出 · 第 ${turn} 轮`), code});
      }
    }
    return events;
  }

  function renderClip() {
    const clip = clips[activeClip];
    const title = text(...clip.title);
    video.setAttribute('aria-label', text('Front and wrist camera views of the simulation. ', '桌前与腕部双路录像，') + title);
    document.getElementById('experimentTitle').textContent = title;
    document.getElementById('experimentBody').textContent = text(...clip.body);
    clip.cues.forEach(([, en, zh], index) => {
      cueList.children[index].lastChild.data = text(en, zh);
    });
    updates = readTrace(activeClip);
    sync();
    playState();
    fullscreenState();
  }

  function showClip(name) {
    if (activeClip === name) return;
    activeClip = name;
    tabs.forEach(tab => tab.setAttribute('aria-pressed', tab.dataset.clip === name));
    if (video.getAttribute('src') !== 'media/isaac-' + name + '.mp4') {
      video.pause();
      video.src = 'media/isaac-' + name + '.mp4';
      video.load();
    }
    cueList.replaceChildren();
    for (const [time] of clips[name].cues) {
      const cue = document.createElement('button');
      cue.type = 'button';
      cue.dataset.time = time;
      const stamp = document.createElement('span');
      stamp.textContent = time.toFixed(2) + ' s';
      cue.append(stamp, document.createTextNode(''));
      cue.addEventListener('click', () => {
        video.pause();
        video.currentTime = time;
        sync();
      });
      cueList.append(cue);
    }
    renderClip();
  }

  document.addEventListener('guide:language', renderClip);
  tabs.forEach(tab => tab.addEventListener('click', () => showClip(tab.dataset.clip)));
  showClip(new URLSearchParams(location.search).get('mode') === 'delta' ? 'delta' : 'primitive');

  // Keep the controls off the two camera views, including when paused.
  video.controls = false;
  document.getElementById('playback').hidden = false;
  function togglePlayback() {
    if (video.paused) {
      video.play().catch(error => {
        if (error.name !== 'AbortError') video.controls = true;
      });
    } else video.pause();
  }
  function playState() {
    play.setAttribute('aria-label', video.paused
      ? text('Play recording', '播放仿真录像')
      : text('Pause recording', '暂停仿真录像'));
    play.querySelector('use').setAttribute('href', video.paused ? '#play' : '#pause');
  }
  play.addEventListener('click', togglePlayback);
  video.addEventListener('click', togglePlayback);
  for (const type of ['play','pause','emptied']) video.addEventListener(type, playState);
  seek.addEventListener('input', () => {
    video.pause();
    video.currentTime = Number(seek.value);
    sync();
  });
  full.hidden = !document.fullscreenEnabled;
  full.addEventListener('click', async () => {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await camera.requestFullscreen();
  });
  function fullscreenState() {
    full.setAttribute('aria-label', document.fullscreenElement
      ? text('Exit fullscreen', '退出全屏')
      : text('Watch recording in fullscreen', '全屏观看录像'));
  }
  document.addEventListener('fullscreenchange', fullscreenState);
  for (const event of ['loadedmetadata','timeupdate','seeked','ended']) video.addEventListener(event, sync);
  // Only one of the instructional animation and the recorded run plays at once.
  for (const player of document.querySelectorAll('video')) {
    player.addEventListener('play', () => {
      for (const other of document.querySelectorAll('video')) {
        if (player !== other && !other.paused) other.pause();
      }
    });
  }
})();

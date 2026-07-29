const $ = selector => document.querySelector(selector);

function toast(text) {
  const node = document.createElement('div');
  node.className = 'toast';
  node.textContent = text;
  document.body.appendChild(node);
  setTimeout(() => node.remove(), 3000);
}

async function callApi(path) {
  try {
    const response = await fetch(path, {cache: 'no-store'});
    const data = await response.json();
    toast(data.ok === false ? `未执行：${data.message || data.error || '当前状态不允许'}` : (data.message || '操作完成'));
    await refresh();
    return data;
  } catch (error) {
    toast(`请求失败：${error}`);
    return null;
  }
}

document.querySelectorAll('[data-api]').forEach(button => {
  button.addEventListener('click', () => callApi(button.dataset.api));
});

const fields = [
  ['模式', 'mode'],
  ['运行', 'running'],
  ['巡线速度', 'patrol_speed'],
  ['避障开关', 'obstacle_avoidance_enabled'],
  ['火警巡检', 'fire_patrol_active'],
  ['等待人员到达', 'waiting_person_arrival'],
  ['救援阶段', 'rescue_phase'],
  ['救援失败原因', 'rescue_failure_reason'],
  ['掉头已请求', 'rescue_turn_requested'],
  ['掉头已完成', 'rescue_turn_completed'],
  ['到达检测已布防', 'rescue_arrival_armed'],
  ['硬件', 'hardware_backend'],
  ['摄像头', 'camera_backend'],
  ['语音板', 'voice_available'],
  ['语音故障', 'voice_error'],
  ['距离(mm)', 'distance_mm'],
  ['动态火焰', 'fire_detected'],
  ['火焰分数', 'fire_score'],
  ['人脸', 'face_detected'],
  ['人脸状态', 'face_reason'],
  ['当前路标', 'landmark'],
  ['行驶方向', 'drive_direction'],
  ['最近安全目标', 'latest_safe_target'],
  ['救援目标', 'rescue_target'],
  ['报警', 'alarm_kind'],
  ['记录次数', 'record_count'],
];

function value(input) {
  return typeof input === 'object' ? JSON.stringify(input) : String(input ?? '');
}

function updateObstacleSwitch(enabled) {
  const on = $('#obstacle-enable');
  const off = $('#obstacle-disable');
  const label = $('#obstacle-state');
  if (!on || !off || !label) return;
  on.classList.toggle('active', Boolean(enabled));
  off.classList.toggle('active', !enabled);
  label.className = `switch-state ${enabled ? 'enabled' : 'disabled'}`;
  label.textContent = enabled ? '当前：避障已开启' : '当前：避障已关闭（只巡线，不绕行）';
}

function updateSpeedControl(status) {
  const slider = $('#patrol-speed');
  const output = $('#patrol-speed-value');
  if (!slider || !output) return;
  const minimum = Number(status.patrol_speed_min ?? 8);
  const maximum = Number(status.patrol_speed_max ?? 12);
  const current = Number(status.patrol_speed ?? 10);
  slider.min = String(minimum);
  slider.max = String(maximum);
  slider.value = String(current);
  output.value = String(current);
  output.textContent = String(current);
}

const speedSlider = $('#patrol-speed');
if (speedSlider) {
  speedSlider.addEventListener('input', () => {
    const output = $('#patrol-speed-value');
    if (output) {
      output.value = speedSlider.value;
      output.textContent = speedSlider.value;
    }
  });
  speedSlider.addEventListener('change', () => {
    callApi(`/api/patrol/speed?value=${encodeURIComponent(speedSlider.value)}`);
  });
}

async function refresh() {
  try {
    const response = await fetch('/api/status', {cache: 'no-store'});
    const status = await response.json();
    updateObstacleSwitch(status.obstacle_avoidance_enabled !== false);
    updateSpeedControl(status);
    $('#status').innerHTML = fields.map(([name, key]) => `<div class="item"><b>${name}</b>${value(status[key])}</div>`).join('');
    const rows = (status.recent_records || []).slice().reverse();
    $('#records').innerHTML = rows.length
      ? rows.map(row => `<div class="landmark"><b>#${row.index} ${row.label}</b><br>${row.kind} · ${row.time} · ${row.source}</div>`).join('')
      : '<p class="hint">尚未记录火焰、人员或路标。</p>';
    $('#events').innerHTML = (status.events || []).slice().reverse().map(event => `<div class="event">[${event.time}] ${event.message}</div>`).join('');
  } catch (error) {
    // Keep the last visible status during a temporary network interruption.
  }
}

refresh();
setInterval(refresh, 900);

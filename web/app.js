const byId = id => document.getElementById(id);
const historyBox = byId('history');
let nonce;
function line(label, content) {
  const p = document.createElement('p');
  const who = document.createElement('strong');
  who.textContent = label + '　';
  p.append(who, document.createTextNode(content));
  historyBox.append(p);
  historyBox.scrollTop = historyBox.scrollHeight;
}
async function call(path, data) {
  const options = data === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json','X-RM75-Session': nonce},body:JSON.stringify(data)};
  const reply = await fetch(path, options);
  const result = await reply.json();
  if (!reply.ok) throw Error(result.error || '请求失败');
  return result;
}
async function connect() {
  const info = await call('/api/status');
  nonce = info.nonce;
  byId('device').textContent = info.board + ' · ' + info.engine;
  byId('status').textContent = '真机已连接';
  byId('send').disabled = false;
  const img = byId('camera');
  function frame() { img.src = '/api/arm/image?t=' + Date.now(); }
  img.onload = () => setTimeout(frame, 400);
  img.onerror = () => setTimeout(frame, 1200);
  frame();
}
for(const button of document.querySelectorAll('.examples button')) {
  button.onclick = () => {byId('command').value = button.textContent; byId('command').focus();};
}
byId('form').onsubmit = async event => {
  event.preventDefault();
  const text = byId('command').value.trim();
  if (!text || byId('send').disabled) return;
  byId('send').disabled = true;
  line('你', text);
  byId('feedback').textContent='正在读取现场并执行指令';
  try {
    const res = await call('/api/arm', {text});
    line('RM75', res.reply);
    byId('feedback').textContent = 'NPU ' + res.inference.wall_s + ' 秒 · 指令 ' + res.seconds + ' 秒';
  } catch(e) {line('RM75',e.message); byId('feedback').textContent='指令已结束';}
  finally {byId('send').disabled = false;}
};
byId('stop').onclick = async () => {
  try {await call('/api/arm/stop',{}); byId('feedback').textContent='已发送停止请求，请核查现场后重新启动控制台';}
  catch(e) {byId('feedback').textContent=e.message;}
};
connect().catch(e => {byId('status').textContent='连接失败'; byId('feedback').textContent=e.message;});

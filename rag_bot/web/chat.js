"use strict";
const $ = selector => document.querySelector(selector);
const paths = {
  sprout: "M12 21v-6C12 8 20 4 22 4c0 7-3 10-10 10M12 17C12 9 5 9 2 9c0 6 4 8 10 8M6 21h12",
  plus: "M12 5v14M5 12h14", menu: "M3 5h18M3 12h18M3 19h18",
  send: "M12 20V4m-7 7 7-7 7 7", arrow: "M6 18 18 6M6 6h12v12",
  book: "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
  card: "M4 5h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2M2 10h20M6 15h3",
  shield: "M12 2q4 3 9 3v6q0 7-9 11-9-4-9-11V5q5 0 9-3M8 12l3 3 5-6",
  home: "M3 10 12 3l9 7v11h-7v-7h-4v7H3z", graph: "M3 3v18h18M7 16v-3m5 3V9m5 7V6",
  chat: "M3 5q0-2 2-2h14q2 0 2 2v11q0 2-2 2H8l-5 4z",
  thumb: "M7 10v11H3V10h4l5-8q4 0 2 7h6q2 0 1 4l-2 7q0 1-3 1H7"
};
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox","0 0 24 24");
  svg.setAttribute("aria-hidden","true");
  svg.innerHTML = '<path stroke="currentColor" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" d="'+paths[name]+'"/>';
  return svg;
}
function node(tag, cls, text) {
  const el = document.createElement(tag);
  el.className = cls;
  if (text) el.textContent = text;
  return el;
}
document.querySelectorAll("[data-icon]").forEach(el => el.append(icon(el.dataset.icon)));
const topics = [
  ["card","Карты","Как банки платят кешбэк?"],
  ["shield","Страхование","Чем ДСАГО отличается от ОСАГО?"],
  ["home","Недвижимость","Как работает счёт эскроу?"],
  ["graph","Кредиты","Кто рассчитывает кредитный рейтинг?"]
];
for (const [image, title, question] of topics) {
  const button = node("button","topic");
  const type = node("span","type");
  const tile = node("span","tile");
  tile.append(icon(image));
  type.append(tile,node("span","category",title),icon("arrow"));
  button.append(type,node("span","",question));
  button.onclick = () => send(question);
  $(".grid").append(button);
}

const filter = $("#topic-filter");
async function loadTags() {
  try {
    const response = await fetch("/tags");
    if (!response.ok) throw new Error();
    const tags = await response.json();
    for (const tag of tags) filter.add(new Option(tag, tag));
    $(".filter").hidden = !tags.length;
  } catch {
    $(".warn").textContent = "Список тем недоступен. Обновите страницу для повторной загрузки.";
  }
}
loadTags();

const key = "fingid.chats.v1";
let chats = [], current = null;
const pending = new Set();
const failed = new Set();
try { chats = JSON.parse(localStorage.getItem(key) || "[]"); }
catch { $(".warn").textContent = "Не удалось загрузить историю в этом браузере."; }
function save() {
  try { localStorage.setItem(key,JSON.stringify(chats)); }
  catch { $(".warn").textContent = "Не удалось сохранить историю в браузере."; }
}
function menu(open) {
  $(".fin").classList.toggle("open", open);
  $("#menu").setAttribute("aria-expanded",String(open));
}
$("#menu").onclick = () => menu(true);
$(".veil").onclick = () => menu(false);
document.onkeydown = e => { if (e.key==="Escape") menu(false); };
document.querySelectorAll("[data-new]").forEach(el => el.onclick = () => select(null));
function select(chat) {
  current = chat;
  filter.value = chat?.turns.at(-1)?.tag || "";
  $("input").value = "";
  menu(false);
  render();
}
function render() {
  const chat = current;
  const nav = $("nav");
  nav.replaceChildren();
  if (!chats.length) nav.append(node("p","empty","Здесь появятся ваши диалоги"));
  chats.forEach(c => {
    const button = node("button", c===chat ? "past sel" : "past");
    button.append(icon("chat"),node("span","",c.turns[0].question));
    button.onclick = () => select(c);
    nav.append(button);
  });
  $(".bar strong").textContent = chat ? chat.turns[0].question : "Финансовый помощник";
  $(".body").classList.toggle("dialog",!!chat);
  $(".hero").hidden = $("#topics").hidden = !!chat;
  document.querySelectorAll(".turn").forEach(el => el.remove());
  if (chat) chat.turns.forEach(t => $(".entry").before(turnView(t,chat)));
  $(".send").disabled = !!chat && pending.has(chat.turns.at(-1));
  $("main").scrollTop = chat ? $("main").scrollHeight : 0;
}
async function post(path, body) {
  const response = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  if (!response.ok) throw new Error(String(response.status));
  return response.json();
}
function turnView(turn, chat) {
  const block = node("article","turn");
  if (turn.tag) block.append(node("div","chosen-tag","Тема · " + turn.tag));
  block.append(node("div","bubble",turn.question));
  if (!turn.result) {
    if (pending.has(turn)) {
      const waiting = node("div","loading","Ищу ответ в базе знаний…");
      waiting.setAttribute("role","status");
      block.append(waiting);
    } else {
      const retry = node("button","retry","Повторить запрос");
      retry.onclick = () => request(chat,turn);
      block.append(node("div","warn",failed.has(turn) ? "Сервис не ответил. Попробуйте ещё раз." : "Запрос прерван."),retry);
    }
    return block;
  }
  const {answer, id} = turn.result;
  // История, записанная предыдущей версией приложения.
  const text = answer.split("\n\nИсточники\n")[0]
    .replace(/[ \t]*\[\d+\]/g, "").replace(/^• \[.+?\]\n/gm, "• ");
  const reply = node("div","reply");
  reply.append($("aside .brand").cloneNode(true),document.createTextNode(text));
  block.append(reply);
  const rating = node("div","rating");
  const label = node("span","",turn.vote ? "Спасибо за оценку!" : "Ответ был полезен?");
  label.setAttribute("aria-live","polite");
  rating.append(label);
  for (const n of [1,-1]) {
    const b = node("button","");
    b.setAttribute("aria-label", n===1 ? "Полезно" : "Не помогло");
    b.setAttribute("aria-pressed",String(turn.vote===n));
    b.append(icon("thumb"));
    if(n===-1) b.firstChild.style.transform="rotate(180deg)";
    b.onclick = async () => {
      const buttons = rating.querySelectorAll("button");
      buttons.forEach(el => el.disabled=true);
      try {
        await post("/feedback",{id,rating:n});
        turn.vote=n;
        save();
        label.textContent="Спасибо за оценку!";
        buttons.forEach(el => el.setAttribute("aria-pressed",String(el===b)));
      } catch { label.textContent="Не удалось сохранить оценку"; }
      finally { buttons.forEach(el => el.disabled=false); }
    };
    rating.append(b);
  }
  block.append(rating);
  return block;
}
async function request(chat,turn) {
  pending.add(turn);
  render();
  const previous = chat.turns.slice(0,chat.turns.indexOf(turn));
  const boundary = previous.findLastIndex(t => (t.tag || "") !== (turn.tag || ""));
  const history=previous.slice(boundary+1).filter(t=>t.result).slice(-2).flatMap(t=>[
    {role:"user",content:t.question},{role:"assistant",content:t.result.answer}
  ]);
  try {
    turn.result=await post("/ask",{question:turn.question,history,tag:turn.tag||null});
    failed.delete(turn);
  } catch { failed.add(turn); }
  finally {
    pending.delete(turn);
    save();
    if (current===chat) render();
  }
}
function send(question) {
  if (!question || (current && pending.has(current.turns.at(-1)))) return;
  if (!current) current={turns:[]};
  const turn={question,tag:filter.value};
  current.turns.push(turn);
  chats=[current,...chats.filter(c=>c!==current)];
  $("input").value="";
  save();
  request(current,turn);
}
$("form").onsubmit=e=>{e.preventDefault(); send($("input").value.trim());};
render();

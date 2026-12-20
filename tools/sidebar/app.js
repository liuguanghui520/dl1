"use strict";

const byId = (id) => document.getElementById(id);
const checked = "已验收";
const zone = {timeZone: "Asia/Shanghai", hour: "2-digit", minute: "2-digit", hourCycle: "h23"};
const time = new Intl.DateTimeFormat("zh-CN", {...zone, second: "2-digit"});
const when = new Intl.DateTimeFormat("zh-CN", {...zone, month: "2-digit", day: "2-digit"});

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

function graphic(tag, props) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props)) node.setAttribute(k, v);
  return node;
}

// The fine contours follow the curve of the stage dial.
const texture = document.querySelector(".contour");
for (let i = 0; i < 21; i++) {
  const d = "M 50 " + (158 + i * 3) + " C 305 " + (80 + i * 2) +
    " 211 " + (26 + 7 * i) + " 352 " + (32 + i * 5) + " S 475 " + (56 + 5 * i) + " 545 " + (-90 + i * 9);
  texture.append(graphic("path", {d}));
}

function overview(phases) {
  const next = phases.find(p => p.state !== "已完成");
  const labels = {P00:"建立协作", P01:"任务规划", P02:"环境与输入自检",
    P03:"解题与验证", P04:"实验与取证", P05:"编写报告", P06:"终审与交付"};
  byId("phase").textContent = next ? next.id + " · " + next.state : "全部已完成";
  byId("heading").textContent = next ? labels[next.id] || next.name : "六份作业已完成";
  const done = phases.filter(p => p.state === "已完成").length;
  byId("ratio").replaceChildren(el("b", "", done), " / " + phases.length);
  const step = 360 / phases.length;
  const gap = 100 / phases.length - 2.8;
  byId("ring").replaceChildren(...phases.map((p, i) =>
    graphic("circle", {cx:50, cy:50, r:45, pathLength:100, "stroke-dasharray":gap + " 100",
      transform:"rotate(" + (-85 + i * step) + " 50 50)", class:p.state === "已完成" ? "filled" : ""})));
  byId("roadmap").replaceChildren(...phases.map(p => {
    const item = el("li", p.state === "已完成" ? "done" : p === next ? "current" : "", p.name);
    item.title = p.id + " " + p.name + " · " + p.state;
    item.setAttribute("aria-label", item.title);
    return item;
  }));
}

function assignment(item) {
  const box = el("details");
  box.id = item.id;
  box.open = Boolean(byId(box.id)?.open);
  const summary = el("summary");
  const art = el("span", "art");
  const icon = graphic("svg", {"aria-hidden":"true"});
  icon.append(graphic("use", {href:"#" + item.id + "-icon"}));
  art.append(icon);
  const name = el("span", "name");
  name.append(item.name, el("span", "hw", item.id));
  const center = el("span", "center");
  const bars = el("span", "bars");
  bars.setAttribute("aria-hidden", "true");
  const done = item.tasks.filter(t => t.state === checked).length;
  const count = el("span", "count");
  count.append(el("b", "", done), " / " + item.tasks.length);
  center.append(name, bars);
  const end = el("span", "end");
  end.append(count, el("span", "date", "目标 " + item.due));
  summary.append(art, center, end);
  box.append(summary, el("p", "note", item.note));
  const states = new Set();
  for (const task of item.tasks) {
    const id = task.id.slice(-7);
    const segment = el("i");
    segment.dataset.state = task.state;
    segment.title = id + " · " + task.state;
    bars.append(segment);
    states.add(task.state);
    const row = el("div", "task");
    const label = el("span", "", task.state);
    label.dataset.state = task.state;
    row.append(el("code", "", id), el("span", "", task.action), label);
    box.append(row);
  }
  const other = [...states].filter(s => s !== checked && s !== "未开始").join("、");
  summary.setAttribute("aria-label", item.id + " " + item.name + "，已验收 " + done + " 项，共 " +
    item.tasks.length + " 项，" + other + " 目标日 " + item.due);
  return box;
}

function renderProgress(data) {
  overview(data.phases);
  byId("goal").textContent = data.goal;
  byId("total").replaceChildren("已验收 ", el("b", "", data.counts[checked] || 0), " / " + data.total + " 项");
  byId("list").replaceChildren(...data.assignments.map(assignment));
  const legend = [];
  for (const state of [checked, "进行中", "待验收", "部分完成", "受阻", "未开始"]) {
    if (!data.counts[state]) continue;
    const line = el("span", "legend", state + " " + data.counts[state]);
    line.dataset.state = state;
    legend.push(line);
  }
  byId("states").replaceChildren(...legend);
}

function commitRow(item) {
  const row = el("div", "commit");
  const link = el("a", "tag", item.label || item.sha.slice(0, 7));
  link.href = "https://github.com/liuguanghui520/dl1/commit/" + item.sha;
  link.title = "查看 GitHub 提交 " + item.sha.slice(0, 7);
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  const date = el("time", "", when.format(new Date(item.at)));
  date.dateTime = item.at;
  const meta = el("div", "meta");
  meta.append(link, date);
  row.append(meta, el("div", "text", item.title));
  return row;
}

function renderGit(git) {
  byId("working").textContent = !git ? "Git 暂不可用" :
    git.pending ? git.pending + " 个文件待提交" : "无待提交改动";
  byId("working").className = git && !git.pending ? "clean" : "";
  byId("groups").textContent = git?.groups.map(g => g.name + " " + g.count).join(" · ") || "";
  const rows = (git?.commits || []).map(commitRow);
  if (rows.length > 3) {
    const older = el("details");
    older.id = "older";
    older.open = Boolean(byId("older")?.open);
    older.append(el("summary", "", "更早的 " + (rows.length - 3) + " 条提交"), ...rows.splice(3));
    rows.push(older);
  }
  byId("commits").replaceChildren(...rows);
}

let busy = false, lastPlan, lastGit;
async function refresh() {
  if (busy || document.hidden) return;
  busy = true;
  const clock = byId("clock");
  const error = byId("error");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 12000);
  try {
    const response = await fetch("/api/progress", {cache: "no-store", signal: ctrl.signal});
    if (!response.ok) throw new Error(response.status === 503 ? "plan" : "server");
    const {git, ...plan} = await response.json();
    const focus = document.activeElement.closest("summary")?.parentElement.id;
    const encodedPlan = JSON.stringify(plan), encodedGit = JSON.stringify(git);
    if (encodedPlan !== lastPlan) renderProgress(plan);
    if (encodedGit !== lastGit) renderGit(git);
    if (focus) byId(focus)?.querySelector("summary")?.focus({preventScroll:true});
    lastPlan = encodedPlan;
    lastGit = encodedGit;
    byId("view").hidden = false;
    error.hidden = true;
    clock.className = "on";
    clock.textContent = "已同步 " + time.format(new Date());
  } catch (e) {
    clock.className = "off";
    clock.textContent = "同步暂停";
    error.textContent = (e.message === "plan" ? "进度表暂不完整。" : "无法连接本地看板。") +
      (lastPlan ? "保留上次同步结果，" : "") + "稍后自动重试。";
    error.hidden = false;
  } finally {
    clearTimeout(timer);
    busy = false;
  }
}

byId("reload").addEventListener("click", refresh);
document.addEventListener("visibilitychange", refresh);
setInterval(refresh, 5000);
refresh();

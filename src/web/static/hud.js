"use strict";

function renderCapacity(id, used, total) {
  const row = byId(id);
  if (!Number.isFinite(used) || !Number.isFinite(total) || total <= 0) {
    row.textContent = "-";
    return;
  }
  const gib = bytes => (bytes / 2 ** 30).toFixed(1);
  row.textContent = `${gib(used)} / ${gib(total)} GiB`;
}

function renderHostMetrics(metrics) {
  const temperature = value => Number.isFinite(value) ? `${value.toFixed(1)} °C` : "-";
  renderCapacity("host-ram", metrics?.ram_used_bytes, metrics?.ram_total_bytes);
  renderCapacity("host-sd", metrics?.sd_used_bytes, metrics?.sd_total_bytes);
  byId("host-temp").textContent = temperature(metrics?.cpu_temp_c);
  byId("host-pmic").textContent = temperature(metrics?.pmic_temp_c);
}

function displayModelName(name) {
  if (!name) return "-";
  if (/^lfm3:1\.7b$/i.test(name)) return "LFM3:1.7B";
  if (!/^hf\.co\//i.test(name)) return name;
  return name.split("/").at(-1)
    .replace(/[:-](?:I?Q\d[\w-]*|BF16|F16|F32)$/i, "")
    .replace(/[-.]GGUF$/i, "")
    .replace(/-(\d+(?:\.\d+)?[BM])$/i, ":$1")
    .replace(/([a-z])-(\d+(?:\.\d+)*)(?=:|$)/i, "$1$2");
}

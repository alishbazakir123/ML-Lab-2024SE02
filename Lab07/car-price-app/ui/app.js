const $ = (id) => document.getElementById(id);
let options = null;

function showError(msg) {
  const r = $("result");
  r.hidden = false;
  r.innerHTML = "";
  const p = document.createElement("p");
  p.className = "error";
  p.textContent = msg;
  r.appendChild(p);
}

function updateHint() {
  const m = options && options.models.find((x) => x.name === $("model").value);
  $("model-hint").textContent = m && m.few_examples
    ? `Only ${m.ads} ads for this model in the data, so the estimate is rougher.` : "";
}

async function loadOptions() {
  try {
    const res = await fetch("/options");
    if (!res.ok) throw new Error();
    options = await res.json();
    $("model").innerHTML = "";
    options.models.forEach((m) => $("model").add(new Option(m.name, m.name)));
    $("model").value = "Civic";
    $("fuel").innerHTML = "";
    options.fuels.forEach((f) => $("fuel").add(new Option(f, f)));
    $("year").min = options.year.min; $("year").max = options.year.max;
    $("km").min = options.km.min; $("km").max = options.km.max;
    updateHint();
  } catch {
    showError("Could not load car choices. Is the API running?");
  }
}

$("model").addEventListener("change", updateHint);

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const year = parseInt($("year").value, 10), km = parseInt($("km").value, 10);
  if (Number.isNaN(year) || year < 1990 || year > 2020) return showError("Enter a year between 1990 and 2020.");
  if (Number.isNaN(km) || km < 0) return showError("Enter mileage in km (0 or more).");

  const btn = $("go");
  btn.disabled = true; btn.textContent = "Estimating…";
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: $("model").value, year, km, fuel: $("fuel").value }),
    });
    const data = await res.json();
    if (!res.ok) {
      const d = data.detail;
      return showError(Array.isArray(d) ? d.map((x) => `${x.loc.slice(-1)}: ${x.msg}`).join("; ") : d || "Something went wrong.");
    }
    const r = $("result");
    r.hidden = false;
    r.innerHTML = "";
    const add = (cls, text) => { const p = document.createElement("p"); p.className = cls; p.textContent = text; r.appendChild(p); };
    add("price", `PKR ${data.estimate_pkr.toLocaleString("en-PK")}`);
    add("lakh", `≈ ${data.estimate_lakh} lakh`);
    add("range", `Typical range: ${data.range_lakh[0]} – ${data.range_lakh[1]} lakh (± average test error)`);
    if (data.warning) add("warn", "⚠ " + data.warning);
  } catch {
    showError("Could not reach the server. Try again.");
  } finally {
    btn.disabled = false; btn.textContent = "Estimate price";
  }
});

loadOptions();

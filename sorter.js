// The same steps as sorter.py, for the web page. Nothing is sent anywhere.
const SURE = 0.8;

function sortMessage(model, text) {
  const words = text.toLowerCase().match(/[a-z]{2,}/g) ?? [];
  const found = new Map();
  words.forEach((word, i) => {
    for (const term of i ? [word, `${words[i - 1]} ${word}`] : [word])
      if (Object.hasOwn(model.weights, term)) found.set(term, (found.get(term) ?? 0) + 1);
  });
  const terms = [...found].map(([term, n]) => ({ term, value: (1 + Math.log(n)) * model.weights[term][0] }));
  const length = Math.hypot(...terms.map((t) => t.value)) || 1;
  const scores = model.bias.map((start, i) => terms.reduce((sum, t) => sum + (t.value / length) * model.weights[t.term][i + 1], start));
  const top = Math.max(...scores);
  const powers = scores.map((s) => Math.exp(s - top));
  const total = powers.reduce((a, b) => a + b, 0);
  const chances = powers.map((p) => p / total);
  const best = chances.indexOf(Math.max(...chances));
  const because = terms
    .map((t) => ({ term: t.term, push: t.value * model.weights[t.term][best + 1] }))
    .filter((t) => t.push > 0)
    .sort((a, b) => b.push - a.push)
    .slice(0, 4)
    .map((t) => t.term);
  return { team: model.teams[best], chance: chances[best], chances, because, askAPerson: !terms.length || chances[best] < SURE };
}

if (typeof module !== "undefined") module.exports = { sortMessage };

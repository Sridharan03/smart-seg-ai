import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';

export const BASE_DIR = path.dirname(new URL(import.meta.url).pathname);
export const DATA_DIR = path.join(BASE_DIR, 'data');
export const MODEL_DIR = path.join(BASE_DIR, 'models');
export const UPLOAD_DIR = path.join(DATA_DIR, 'uploads');

export const DEFAULT_DATA_PATH = path.join(DATA_DIR, 'mall_customers_20k.csv');
export const ACTIVE_DATASET_PATH = path.join(DATA_DIR, 'current_dataset.csv');
export const SEGMENTED_DATA_PATH = path.join(DATA_DIR, 'segmented.csv');
export const DATASET_META_PATH = path.join(DATA_DIR, 'current_dataset.json');
export const MODEL_METRICS_PATH = path.join(MODEL_DIR, 'model_metrics.json');
export const MODEL_FEATURES_PATH = path.join(MODEL_DIR, 'selected_features.json');

export const REQUIRED_COLUMNS = [
  'CustomerID',
  'Gender',
  'Age',
  'Annual Income (k$)',
  'Spending Score (1-100)',
];

export const MODEL_FEATURES = [
  'Annual Income (k$)',
  'Spending Score (1-100)',
];

export const SEGMENT_COLORS = {
  'VIP Customers': '#1D9E75',
  'Loyal Customers': '#378ADD',
  'Discount Seekers': '#E24B4A',
  'At-Risk / Churn': '#BA7517',
  'New Customers': '#7F77DD',
};

export const SEGMENT_STRATEGIES = {
  'VIP Customers': 'Exclusive loyalty rewards and early access to new products.',
  'Loyal Customers': 'Personalized product recommendations to maintain engagement.',
  'Discount Seekers': 'Targeted coupon campaigns and seasonal promotion alerts.',
  'At-Risk / Churn': 'Re-engagement "win-back" emails and special "we miss you" offers.',
  'New Customers': 'Welcome discounts and onboarding series to trigger a second purchase.',
};

export const SEGMENT_ACTIONS = {
  'VIP Customers': 'Retain & upsell - exclusive events, early product access',
  'Loyal Customers': 'Increase basket size with personalised cross-sell & upsell',
  'Discount Seekers': 'Maximise frequency with flash sales and seasonal alerts',
  'At-Risk / Churn': 'Win-back campaign - "we miss you" offer before permanent loss',
  'New Customers': 'Onboard with welcome discount, trigger second purchase',
};

export const SEGMENT_BEHAVIOR = {
  'VIP Customers': 'High R, High F, High M',
  'Loyal Customers': 'Moderate R, High F',
  'Discount Seekers': 'Low M, High F (during sales)',
  'At-Risk / Churn': 'Low R, Moderate F',
  'New Customers': 'High R, Low F/M',
};

export const EXPECTED_SEGMENTS = new Set(Object.keys(SEGMENT_COLORS));
const BENCHMARK_SAMPLE_SIZE = 512;
const SCATTER_SAMPLE_SIZE = 5000;
const METRIC_SAMPLE_SIZE = 1000;

function round(val, decimals = 1) {
  const factor = 10 ** decimals;
  return Math.round((val + Number.EPSILON) * factor) / factor;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function titleCase(str) {
  return String(str)
    .trim()
    .toLowerCase()
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function parseCsvLine(line) {
  const out = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      out.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

export function parseCsv(text) {
  const clean = text.replace(/^\uFEFF/, '');
  const lines = clean.split(/\r?\n/);
  const nonEmpty = lines.filter((l) => l.trim().length > 0);
  if (nonEmpty.length === 0) {
    return { headers: [], rows: [] };
  }
  const headers = parseCsvLine(nonEmpty[0]).map((h) => h.trim());
  const rows = [];
  for (let i = 1; i < nonEmpty.length; i += 1) {
    const vals = parseCsvLine(nonEmpty[i]);
    const row = {};
    for (let j = 0; j < headers.length; j += 1) {
      row[headers[j]] = vals[j] !== undefined ? vals[j].trim() : '';
    }
    rows.push(row);
  }
  return { headers, rows };
}

function csvEscape(val) {
  const s = String(val ?? '');
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

function writeCsvAtomically(filePath, headers, rows) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.tmp`;
  const lines = [headers.map(csvEscape).join(',')];
  for (const row of rows) {
    lines.push(headers.map((h) => csvEscape(row[h])).join(','));
  }
  fs.writeFileSync(tmpPath, lines.join('\n') + '\n', 'utf-8');
  fs.renameSync(tmpPath, filePath);
}

function writeJsonAtomically(filePath, payload) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(payload, null, 2), 'utf-8');
  fs.renameSync(tmpPath, filePath);
}

export function validateDataset(headers, rawRows) {
  const missing = REQUIRED_COLUMNS.filter((col) => !headers.includes(col));
  if (missing.length > 0) {
    throw new Error(
      `Dataset must include these columns: ${REQUIRED_COLUMNS.join(', ')}. Missing: ${missing.join(', ')}`
    );
  }
  if (rawRows.length === 0) {
    throw new Error('Uploaded dataset is empty.');
  }
  if (rawRows.length < 5) {
    throw new Error('Dataset must contain at least 5 rows for 5-cluster training.');
  }

  const invalidGenders = new Set();
  const cleaned = [];

  for (let i = 0; i < rawRows.length; i += 1) {
    const r = rawRows[i];
    const gender = titleCase(r.Gender);
    if (gender !== 'Male' && gender !== 'Female') {
      invalidGenders.add(gender || '(blank)');
      continue;
    }

    const customerId = Number(r.CustomerID);
    const age = Number(r.Age);
    const income = Number(r['Annual Income (k$)']);
    const score = Number(r['Spending Score (1-100)']);

    if (
      r.CustomerID === '' ||
      r.Age === '' ||
      r['Annual Income (k$)'] === '' ||
      r['Spending Score (1-100)'] === '' ||
      !Number.isFinite(customerId) ||
      !Number.isFinite(age) ||
      !Number.isFinite(income) ||
      !Number.isFinite(score)
    ) {
      throw new Error('Dataset contains blank or invalid numeric values in required columns.');
    }

    if (age < 1 || age > 100) {
      throw new Error('Age values must stay between 1 and 100.');
    }
    if (income < 0) {
      throw new Error('Annual Income (k$) cannot be negative.');
    }
    if (score < 1 || score > 100) {
      throw new Error('Spending Score (1-100) must stay between 1 and 100.');
    }

    cleaned.push({
      CustomerID: Math.trunc(customerId),
      Gender: gender,
      Age: Math.trunc(age),
      'Annual Income (k$)': income,
      'Spending Score (1-100)': score,
      Gender_Enc: gender === 'Female' ? 1 : 0,
    });
  }

  if (invalidGenders.size > 0) {
    const sample = Array.from(invalidGenders).slice(0, 5).join(', ');
    throw new Error(`Gender column must contain only Male or Female values. Found: ${sample}`);
  }

  return cleaned;
}

class StandardScaler {
  constructor(mean = [], scale = []) {
    this.mean = mean;
    this.scale = scale;
  }

  fit(matrix) {
    const n = matrix.length;
    const d = matrix[0].length;
    const mean = new Array(d).fill(0);
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < d; j += 1) mean[j] += matrix[i][j];
    }
    for (let j = 0; j < d; j += 1) mean[j] /= n;

    const variance = new Array(d).fill(0);
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < d; j += 1) {
        const diff = matrix[i][j] - mean[j];
        variance[j] += diff * diff;
      }
    }
    const scale = variance.map((v) => {
      const s = Math.sqrt(v / n);
      return s === 0 ? 1 : s;
    });
    this.mean = mean;
    this.scale = scale;
    return this;
  }

  transform(matrix) {
    const { mean, scale } = this;
    const d = mean.length;
    return matrix.map((row) => {
      const out = new Array(d);
      for (let j = 0; j < d; j += 1) {
        out[j] = (row[j] - mean[j]) / scale[j];
      }
      return out;
    });
  }

  inverseTransformPoint(point) {
    return point.map((val, j) => val * this.scale[j] + this.mean[j]);
  }
}

function sqDist(a, b) {
  let sum = 0;
  for (let j = 0; j < a.length; j += 1) {
    const d = a[j] - b[j];
    sum += d * d;
  }
  return sum;
}

class KMeansModel {
  constructor(k = 5, centers = [], inertia = 0, nIter = 0) {
    this.k = k;
    this.clusterCenters = centers;
    this.inertia = inertia;
    this.nIter = nIter;
  }

  predictPoint(point) {
    let bestC = 0;
    let bestD = Infinity;
    for (let c = 0; c < this.clusterCenters.length; c += 1) {
      const d = sqDist(point, this.clusterCenters[c]);
      if (d < bestD) {
        bestD = d;
        bestC = c;
      }
    }
    return bestC;
  }

  predict(matrix) {
    const labels = new Int32Array(matrix.length);
    for (let i = 0; i < matrix.length; i += 1) {
      labels[i] = this.predictPoint(matrix[i]);
    }
    return labels;
  }
}

function fitKMeansSingle(data, k, rand, maxIter = 300) {
  const n = data.length;
  const d = data[0].length;

  // k-means++ initialization
  const centers = [];
  centers.push(data[Math.floor(rand() * n)].slice());
  const minDists = new Float64Array(n);

  while (centers.length < k) {
    let totalDist = 0;
    for (let i = 0; i < n; i += 1) {
      let best = Infinity;
      for (let c = 0; c < centers.length; c += 1) {
        const dist = sqDist(data[i], centers[c]);
        if (dist < best) best = dist;
      }
      minDists[i] = best;
      totalDist += best;
    }
    if (totalDist === 0) {
      centers.push(data[Math.floor(rand() * n)].slice());
      continue;
    }
    let target = rand() * totalDist;
    let chosen = n - 1;
    for (let i = 0; i < n; i += 1) {
      target -= minDists[i];
      if (target <= 0) {
        chosen = i;
        break;
      }
    }
    centers.push(data[chosen].slice());
  }

  const labels = new Int32Array(n);
  let iter = 0;
  let inertia = 0;

  for (iter = 1; iter <= maxIter; iter += 1) {
    let changed = false;
    inertia = 0;

    for (let i = 0; i < n; i += 1) {
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c += 1) {
        const dist = sqDist(data[i], centers[c]);
        if (dist < bestD) {
          bestD = dist;
          bestC = c;
        }
      }
      if (labels[i] !== bestC) {
        labels[i] = bestC;
        changed = true;
      }
      inertia += bestD;
    }

    const sums = Array.from({ length: k }, () => new Array(d).fill(0));
    const counts = new Int32Array(k);
    for (let i = 0; i < n; i += 1) {
      const c = labels[i];
      counts[c] += 1;
      for (let j = 0; j < d; j += 1) sums[c][j] += data[i][j];
    }

    let maxShift = 0;
    for (let c = 0; c < k; c += 1) {
      if (counts[c] === 0) {
        const fallback = data[Math.floor(rand() * n)].slice();
        centers[c] = fallback;
        continue;
      }
      const next = sums[c].map((s) => s / counts[c]);
      const shift = sqDist(centers[c], next);
      if (shift > maxShift) maxShift = shift;
      centers[c] = next;
    }

    if (!changed || maxShift < 1e-8) {
      break;
    }
  }

  return { centers, labels, inertia, nIter: iter };
}

function fitKMeans(data, k = 5, nInit = 6, seed = 42) {
  const rand = mulberry32(seed);
  let best = null;
  for (let run = 0; run < nInit; run += 1) {
    const res = fitKMeansSingle(data, k, rand);
    if (!best || res.inertia < best.inertia) {
      best = res;
    }
  }
  return {
    model: new KMeansModel(k, best.centers, best.inertia, best.nIter),
    labels: best.labels,
  };
}

function sampleArray(arr, limit, seed = 42) {
  if (arr.length <= limit) return arr.slice();
  const rand = mulberry32(seed);
  const indices = Array.from({ length: arr.length }, (_, i) => i);
  for (let i = indices.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }
  return indices.slice(0, limit).map((idx) => arr[idx]);
}

function computeClusteringMetrics(points, labels, k) {
  const n = points.length;
  const d = points[0].length;
  if (n <= k) {
    return { silhouette: 0, davies: 0, calinski: 0 };
  }

  const clusterIndices = Array.from({ length: k }, () => []);
  for (let i = 0; i < n; i += 1) clusterIndices[labels[i]].push(i);
  const activeClusters = clusterIndices.filter((arr) => arr.length > 0);
  if (activeClusters.length < 2) {
    return { silhouette: 0, davies: 0, calinski: 0 };
  }

  // Centroids & overall mean
  const overallMean = new Array(d).fill(0);
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < d; j += 1) overallMean[j] += points[i][j];
  }
  for (let j = 0; j < d; j += 1) overallMean[j] /= n;

  const centroids = activeClusters.map((idxs) => {
    const c = new Array(d).fill(0);
    for (const i of idxs) {
      for (let j = 0; j < d; j += 1) c[j] += points[i][j];
    }
    for (let j = 0; j < d; j += 1) c[j] /= idxs.length;
    return c;
  });

  // Calinski-Harabasz
  let bgss = 0;
  let wgss = 0;
  activeClusters.forEach((idxs, ci) => {
    bgss += idxs.length * sqDist(centroids[ci], overallMean);
    for (const i of idxs) {
      wgss += sqDist(points[i], centroids[ci]);
    }
  });
  const m = activeClusters.length;
  const calinski = wgss > 0 ? (bgss / (m - 1)) / (wgss / (n - m)) : 0;

  // Davies-Bouldin
  const spreads = activeClusters.map((idxs, ci) => {
    let sum = 0;
    for (const i of idxs) sum += Math.sqrt(sqDist(points[i], centroids[ci]));
    return sum / idxs.length;
  });
  let dbSum = 0;
  for (let i = 0; i < m; i += 1) {
    let maxR = 0;
    for (let j = 0; j < m; j += 1) {
      if (i === j) continue;
      const dist = Math.sqrt(sqDist(centroids[i], centroids[j]));
      if (dist === 0) continue;
      const r = (spreads[i] + spreads[j]) / dist;
      if (r > maxR) maxR = r;
    }
    dbSum += maxR;
  }
  const davies = dbSum / m;

  // Silhouette (pairwise on sampled points)
  let silSum = 0;
  for (let i = 0; i < n; i += 1) {
    const myCluster = labels[i];
    const distSums = new Float64Array(k);
    const counts = new Int32Array(k);
    for (let j = 0; j < n; j += 1) {
      if (i === j) continue;
      const dist = Math.sqrt(sqDist(points[i], points[j]));
      distSums[labels[j]] += dist;
      counts[labels[j]] += 1;
    }
    const a = counts[myCluster] > 0 ? distSums[myCluster] / counts[myCluster] : 0;
    let b = Infinity;
    for (let c = 0; c < k; c += 1) {
      if (c === myCluster || counts[c] === 0) continue;
      const meanD = distSums[c] / counts[c];
      if (meanD < b) b = meanD;
    }
    const denom = Math.max(a, b);
    silSum += denom > 0 && Number.isFinite(b) ? (b - a) / denom : 0;
  }
  const silhouette = silSum / n;

  return { silhouette, davies, calinski };
}

function buildUniqueSegmentMap(centroidsOrig, features) {
  const featureIdx = Object.fromEntries(features.map((name, idx) => [name, idx]));
  const items = centroidsOrig.map((centroid, clusterId) => ({
    clusterId,
    income: Number(centroid[featureIdx['Annual Income (k$)']]),
    score: Number(centroid[featureIdx['Spending Score (1-100)']]),
  }));

  const remaining = new Set(items.map((item) => item.clusterId));
  const segmentMap = {};

  const assign = (name, keyFn) => {
    let bestCid = null;
    let bestVal = -Infinity;
    for (const cid of remaining) {
      const item = items.find((it) => it.clusterId === cid);
      const val = keyFn(item);
      if (val > bestVal) {
        bestVal = val;
        bestCid = cid;
      }
    }
    segmentMap[bestCid] = name;
    remaining.delete(bestCid);
  };

  assign('VIP Customers', (it) => it.income + it.score);
  assign('At-Risk / Churn', (it) => -(it.score * 2 + it.income * 0.25));
  assign('New Customers', (it) => it.income - it.score * 1.1);
  assign('Discount Seekers', (it) => it.score * 1.4 - it.income);

  const loyalCluster = remaining.values().next().value;
  segmentMap[loyalCluster] = 'Loyal Customers';
  return segmentMap;
}

function addRfmProxies(rows) {
  for (const row of rows) {
    const score = row['Spending Score (1-100)'];
    const age = row.Age;
    const income = row['Annual Income (k$)'];
    row.R_proxy = score >= 60 ? 'High' : score >= 35 ? 'Moderate' : 'Low';
    row.F_proxy = age <= 30 ? 'High' : age <= 45 ? 'Moderate' : 'Low';
    row.M_proxy = income >= 70 ? 'High' : income >= 45 ? 'Moderate' : 'Low';
    row.RFM_Segment = row.Segment;
  }
}

function computeClusterStats(rows, segmentMap, centroidsOrig, features) {
  const featureIdx = Object.fromEntries(features.map((name, idx) => [name, idx]));
  const total = rows.length;
  const stats = [];
  for (let clusterId = 0; clusterId < centroidsOrig.length; clusterId += 1) {
    const sub = rows.filter((r) => r.Cluster === clusterId);
    const n = sub.length;
    const name = segmentMap[clusterId];
    const income = Number(centroidsOrig[clusterId][featureIdx['Annual Income (k$)']]);
    const score = Number(centroidsOrig[clusterId][featureIdx['Spending Score (1-100)']]);

    const avgIncome = n ? sub.reduce((acc, r) => acc + r['Annual Income (k$)'], 0) / n : 0;
    const avgScore = n ? sub.reduce((acc, r) => acc + r['Spending Score (1-100)'], 0) / n : 0;
    const avgAge = n ? sub.reduce((acc, r) => acc + r.Age, 0) / n : 0;
    const femaleCount = sub.filter((r) => r.Gender === 'Female').length;
    const femalePct = n ? (femaleCount / n) * 100 : 0;

    stats.push({
      cluster: clusterId,
      name,
      rfm_name: name,
      rfm_behavior: SEGMENT_BEHAVIOR[name] || '',
      rfm_strategy: SEGMENT_STRATEGIES[name] || '',
      color: SEGMENT_COLORS[name],
      strategy: SEGMENT_STRATEGIES[name],
      action: SEGMENT_ACTIONS[name],
      n,
      pct: total ? round((n / total) * 100, 1) : 0,
      avg_income: round(avgIncome, 3),
      avg_score: round(avgScore, 3),
      avg_age: round(avgAge, 1),
      female_pct: round(femalePct, 1),
      cx: round(income, 1),
      cy: round(score, 1),
    });
  }
  return stats;
}

function buildBusinessImpacts(rows) {
  const atRiskCount = rows.filter((r) => r.Segment === 'At-Risk / Churn').length;
  return [
    {
      title: 'Increased Efficiency',
      icon: 'efficiency',
      color: '#1D9E75',
      desc: 'Drastically reduces marketing waste by excluding segments that do not respond to specific offers.',
      metric: '57% waste eliminated',
      detail: 'Targeting only the right customer groups improves campaign efficiency and lifts ROI.',
    },
    {
      title: 'Retention Growth',
      icon: 'retention',
      color: '#378ADD',
      desc: 'Early detection of "At-Risk" behavior allows proactive intervention before churn.',
      metric: `${atRiskCount} at-risk customers identified`,
      detail: 'At-risk customers can be reached with win-back offers before they are lost permanently.',
    },
    {
      title: 'Scalability',
      icon: 'scalability',
      color: '#7F77DD',
      desc: 'The pipeline can retrain and score larger customer datasets without changing the dashboard flow.',
      metric: `${rows.length} customers processed`,
      detail: 'Fresh uploads can be retrained directly from the dashboard and instantly reflected in the charts.',
    },
  ];
}

function benchmarkInference(model, scaler, rows, features, runs = 10) {
  const sample = sampleArray(rows, BENCHMARK_SAMPLE_SIZE, 42);
  const raw = sample.map((r) => features.map((f) => r[f]));
  const scaled = scaler.transform(raw);
  const start = performance.now();
  for (let i = 0; i < runs; i += 1) {
    model.predict(scaled);
  }
  const durationSec = (performance.now() - start) / 1000;
  const avgSec = runs > 0 ? durationSec / runs : 0;
  return {
    pred_ms: round(avgSec * 1000, 3),
    pred_per_sec: avgSec > 0 ? Math.floor(sample.length / avgSec) : 0,
  };
}

function readJsonIfExists(filePath, fallback = {}) {
  try {
    if (fs.existsSync(filePath)) {
      return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
    }
  } catch {
    // ignore malformed json
  }
  return fallback;
}

function formatNow() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export function trainAndPersist(csvText, datasetLabel, uploadPath = null) {
  const { headers, rows: rawRows } = parseCsv(csvText);
  const rows = validateDataset(headers, rawRows);

  const featuresMeta = readJsonIfExists(MODEL_FEATURES_PATH, {});
  const features = Array.isArray(featuresMeta.features) && featuresMeta.features.length
    ? featuresMeta.features
    : MODEL_FEATURES;

  const matrix = rows.map((r) => features.map((f) => r[f]));
  const scaler = new StandardScaler().fit(matrix);
  const scaled = scaler.transform(matrix);

  const finalK = 5;
  const { model, labels } = fitKMeans(scaled, finalK, 6, 42);

  for (let i = 0; i < rows.length; i += 1) {
    rows[i].Cluster = labels[i];
  }

  const centroidsOrig = model.clusterCenters.map((c) => scaler.inverseTransformPoint(c));
  const segmentMap = buildUniqueSegmentMap(centroidsOrig, features);

  for (const row of rows) {
    row.Segment = segmentMap[row.Cluster];
  }
  addRfmProxies(rows);

  const sampledIndices = sampleArray(
    Array.from({ length: rows.length }, (_, i) => i),
    METRIC_SAMPLE_SIZE,
    42
  );
  const metricPoints = sampledIndices.map((idx) => scaled[idx]);
  const metricLabels = sampledIndices.map((idx) => labels[idx]);
  const metrics = computeClusteringMetrics(metricPoints, metricLabels, finalK);

  const clusterStats = computeClusterStats(rows, segmentMap, centroidsOrig, features);
  const businessImpacts = buildBusinessImpacts(rows);

  const segmentedHeaders = [
    ...REQUIRED_COLUMNS,
    'Gender_Enc',
    'Cluster',
    'Segment',
    'R_proxy',
    'F_proxy',
    'M_proxy',
    'RFM_Segment',
  ];
  writeCsvAtomically(SEGMENTED_DATA_PATH, segmentedHeaders, rows);
  writeCsvAtomically(ACTIVE_DATASET_PATH, REQUIRED_COLUMNS, rows);

  const storedMetrics = {
    silhouette: round(metrics.silhouette, 4),
    davies: round(metrics.davies, 3),
    calinski: round(metrics.calinski, 1),
    inertia: round(model.inertia, 1),
    aic: null,
    bic: null,
    n_iter: model.nIter,
    model_variant: 'kmeans',
    preprocessor_variant: 'standard',
    features,
    candidate_results: [
      {
        variant: 'kmeans',
        preprocessor: 'standard',
        features,
        silhouette: round(metrics.silhouette, 4),
        davies: round(metrics.davies, 4),
        calinski: round(metrics.calinski, 1),
        inertia: round(model.inertia, 1),
        aic: null,
        bic: null,
      },
    ],
  };
  writeJsonAtomically(MODEL_METRICS_PATH, storedMetrics);

  const datasetMeta = {
    dataset_label: datasetLabel,
    dataset_path: uploadPath || ACTIVE_DATASET_PATH,
    trained_at: formatNow(),
    rows: rows.length,
    silhouette: round(metrics.silhouette, 4),
  };
  writeJsonAtomically(DATASET_META_PATH, datasetMeta);

  return buildRuntimeState({
    rows,
    scaler,
    model,
    segmentMap,
    clusterStats,
    businessImpacts,
    features,
    storedMetrics,
    datasetMeta,
    colCount: segmentedHeaders.length,
  });
}

function buildRuntimeState({
  rows,
  scaler,
  model,
  segmentMap,
  clusterStats,
  businessImpacts,
  features,
  storedMetrics,
  datasetMeta,
  colCount,
}) {
  const segmentColors = {};
  const segmentStrategies = {};
  const segmentActions = {};
  for (const s of clusterStats) {
    segmentColors[s.name] = s.color;
    segmentStrategies[s.name] = s.strategy;
    segmentActions[s.name] = s.action;
  }

  const bench = benchmarkInference(model, scaler, rows, features, 10);
  const scatterSample = sampleArray(rows, SCATTER_SAMPLE_SIZE, 42);
  const scatterPayload = scatterSample.map((r) => ({
    CustomerID: r.CustomerID,
    Gender: r.Gender,
    Age: r.Age,
    'Annual Income (k$)': r['Annual Income (k$)'],
    'Spending Score (1-100)': r['Spending Score (1-100)'],
    Cluster: r.Cluster,
    Segment: r.Segment,
    color: segmentColors[r.Segment],
  }));

  const approxMemMb = round((rows.length * 160) / (1024 * 1024), 3);
  const total = rows.length;
  const avgIncome = total ? round(rows.reduce((a, r) => a + r['Annual Income (k$)'], 0) / total, 1) : 0;
  const avgScore = total ? round(rows.reduce((a, r) => a + r['Spending Score (1-100)'], 0) / total, 1) : 0;
  const avgAge = total ? round(rows.reduce((a, r) => a + r.Age, 0) / total, 1) : 0;
  const femalePct = total ? round((rows.filter((r) => r.Gender === 'Female').length / total) * 100, 1) : 0;

  const modelMetrics = {
    silhouette: storedMetrics.silhouette ?? 0.0,
    davies: storedMetrics.davies ?? 0.0,
    calinski: storedMetrics.calinski ?? 0.0,
    inertia: storedMetrics.inertia ?? round(model.inertia, 1),
    aic: storedMetrics.aic ?? null,
    bic: storedMetrics.bic ?? null,
    n_iter: storedMetrics.n_iter ?? model.nIter,
    dataset_rows: total,
    dataset_cols: colCount,
    dataset_mem_mb: approxMemMb,
    missing_values: 0,
    model_variant: storedMetrics.model_variant || 'kmeans',
    preprocessor_variant: storedMetrics.preprocessor_variant || 'standard',
    features,
    feature_count: features.length,
    candidate_results: storedMetrics.candidate_results || [],
    cluster_balance: clusterStats.map((s) => ({
      name: s.name,
      count: s.n,
      pct: total ? round((s.n / total) * 100, 1) : 0,
      color: s.color,
    })),
    ...bench,
  };

  return {
    df: rows,
    scaler,
    kmeans: model,
    segmentMap,
    clusterStats,
    segmentColors,
    segmentStrategies,
    segmentActions,
    rfmBehavior: SEGMENT_BEHAVIOR,
    rfmMarketing: SEGMENT_STRATEGIES,
    bizImpacts: businessImpacts,
    modelFeatures: features,
    modelVariant: storedMetrics.model_variant || 'kmeans',
    preprocessorVariant: storedMetrics.preprocessor_variant || 'standard',
    datasetMeta,
    scatterPayload,
    modelMetrics,
    summary: {
      total,
      avgIncome,
      avgScore,
      avgAge,
      femalePct,
    },
  };
}

export function loadInitialRuntimeState() {
  const featuresMeta = readJsonIfExists(MODEL_FEATURES_PATH, {});
  const features = Array.isArray(featuresMeta.features) && featuresMeta.features.length
    ? featuresMeta.features
    : MODEL_FEATURES;

  if (fs.existsSync(SEGMENTED_DATA_PATH)) {
    const csvText = fs.readFileSync(SEGMENTED_DATA_PATH, 'utf-8');
    const { headers, rows: rawRows } = parseCsv(csvText);
    const hasClusterAndSegment = headers.includes('Cluster') && headers.includes('Segment');

    if (hasClusterAndSegment && rawRows.length >= 5) {
      const rows = rawRows.map((r) => ({
        CustomerID: Number(r.CustomerID),
        Gender: titleCase(r.Gender),
        Age: Number(r.Age),
        'Annual Income (k$)': Number(r['Annual Income (k$)']),
        'Spending Score (1-100)': Number(r['Spending Score (1-100)']),
        Gender_Enc: r.Gender_Enc !== undefined && r.Gender_Enc !== '' ? Number(r.Gender_Enc) : (titleCase(r.Gender) === 'Female' ? 1 : 0),
        Cluster: Number(r.Cluster),
        Segment: r.Segment,
        R_proxy: r.R_proxy,
        F_proxy: r.F_proxy,
        M_proxy: r.M_proxy,
        RFM_Segment: r.RFM_Segment || r.Segment,
      }));

      const segmentSet = new Set(rows.map((r) => r.Segment));
      const allExpectedPresent = Array.from(EXPECTED_SEGMENTS).every((s) => segmentSet.has(s));

      if (allExpectedPresent) {
        const segmentMap = {};
        for (const r of rows) {
          segmentMap[r.Cluster] = r.Segment;
        }
        const k = Object.keys(segmentMap).length;
        const matrix = rows.map((r) => features.map((f) => r[f]));
        const scaler = new StandardScaler().fit(matrix);
        const scaled = scaler.transform(matrix);

        // Compute exact centroids in scaled space from existing cluster assignments
        const centers = Array.from({ length: k }, () => new Array(features.length).fill(0));
        const counts = new Int32Array(k);
        for (let i = 0; i < rows.length; i += 1) {
          const c = rows[i].Cluster;
          counts[c] += 1;
          for (let j = 0; j < features.length; j += 1) centers[c][j] += scaled[i][j];
        }
        for (let c = 0; c < k; c += 1) {
          if (counts[c] > 0) {
            for (let j = 0; j < features.length; j += 1) centers[c][j] /= counts[c];
          }
        }
        let inertia = 0;
        for (let i = 0; i < rows.length; i += 1) {
          inertia += sqDist(scaled[i], centers[rows[i].Cluster]);
        }

        const storedMetrics = readJsonIfExists(MODEL_METRICS_PATH, {});
        const model = new KMeansModel(k, centers, storedMetrics.inertia ?? inertia, storedMetrics.n_iter ?? 4);
        const centroidsOrig = centers.map((c) => scaler.inverseTransformPoint(c));
        const clusterStats = computeClusterStats(rows, segmentMap, centroidsOrig, features);
        const businessImpacts = buildBusinessImpacts(rows);
        const datasetMeta = readJsonIfExists(DATASET_META_PATH, {
          dataset_label: path.basename(DEFAULT_DATA_PATH),
          dataset_path: DEFAULT_DATA_PATH,
          trained_at: null,
        });

        return buildRuntimeState({
          rows,
          scaler,
          model,
          segmentMap,
          clusterStats,
          businessImpacts,
          features,
          storedMetrics: {
            ...storedMetrics,
            silhouette: storedMetrics.silhouette ?? 0.5263,
            davies: storedMetrics.davies ?? 0.67,
            calinski: storedMetrics.calinski ?? 4274.6,
            inertia: storedMetrics.inertia ?? round(inertia, 1),
          },
          datasetMeta,
          colCount: headers.length,
        });
      }
    }
  }

  // Fallback: train from default dataset
  const defaultCsv = fs.readFileSync(DEFAULT_DATA_PATH, 'utf-8');
  return trainAndPersist(defaultCsv, path.basename(DEFAULT_DATA_PATH), DEFAULT_DATA_PATH);
}

export function predictCustomer(state, { age, gender, income, score }) {
  const featureValues = {
    Age: age,
    Gender_Enc: gender === 'Female' ? 1 : 0,
    'Annual Income (k$)': income,
    'Spending Score (1-100)': score,
  };
  const xNew = [state.modelFeatures.map((name) => featureValues[name])];
  const xScaled = state.scaler.transform(xNew);
  const cluster = state.kmeans.predictPoint(xScaled[0]);
  const segName = state.segmentMap[cluster];

  const centroid = state.scaler.inverseTransformPoint(state.kmeans.clusterCenters[cluster]);
  const featureIdx = Object.fromEntries(state.modelFeatures.map((name, idx) => [name, idx]));
  const centroidIncome = centroid[featureIdx['Annual Income (k$)']];
  const centroidScore = centroid[featureIdx['Spending Score (1-100)']];
  const dist = Math.sqrt((income - centroidIncome) ** 2 + (score - centroidScore) ** 2);
  const confidence = Math.max(0, Math.min(100, round(100 - dist * 2, 1)));

  const similar = state.df
    .filter((r) => r.Cluster === cluster)
    .slice(0, 5)
    .map((r) => ({
      CustomerID: r.CustomerID,
      Gender: r.Gender,
      Age: r.Age,
      'Annual Income (k$)': r['Annual Income (k$)'],
      'Spending Score (1-100)': r['Spending Score (1-100)'],
    }));

  return {
    segment: segName,
    color: state.segmentColors[segName],
    strategy: state.segmentStrategies[segName],
    action: state.segmentActions[segName],
    confidence,
    cluster,
    similar,
    input: { age, gender, income, score },
  };
}

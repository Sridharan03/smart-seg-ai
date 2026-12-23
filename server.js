import fs from 'node:fs';
import path from 'node:path';
import express from 'express';
import multer from 'multer';
import {
  BASE_DIR,
  REQUIRED_COLUMNS,
  UPLOAD_DIR,
  loadInitialRuntimeState,
  predictCustomer,
  trainAndPersist,
} from './ml.js';

const PORT = Number(process.env.PORT || 3000);
const CHAT_HISTORY_LIMIT = 8;
const GROQ_API_URL = 'https://api.groq.com/openai/v1/chat/completions';
const CONTACT_DETAILS = {
  team: 'BRO CODERS',
  email: 'btechece241829@smvec.ac.in',
  phone: '+91 6374160551',
  hours: 'Mon - Sat, 9:00 AM - 6:00 PM',
};
const MAX_CUSTOMERS_PER_PAGE = 500;

fs.mkdirSync(UPLOAD_DIR, { recursive: true });

let runtimeState = loadInitialRuntimeState();

const app = express();
app.set('view engine', 'ejs');
app.set('views', path.join(BASE_DIR, 'views'));

app.use(express.json({ limit: '2mb' }));
app.use(express.urlencoded({ extended: true }));
app.use('/static', express.static(path.join(BASE_DIR, 'static')));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 },
});

function sanitizeFilename(name) {
  return path.basename(name || 'upload.csv').replace(/[^a-zA-Z0-9._-]/g, '_');
}

function timestampForFile() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
}

function dashboardContext(extra = {}) {
  return {
    total: runtimeState.summary.total,
    avg_income: runtimeState.summary.avgIncome,
    avg_score: runtimeState.summary.avgScore,
    avg_age: runtimeState.summary.avgAge,
    female_pct: runtimeState.summary.femalePct,
    cluster_stats: runtimeState.clusterStats,
    dataset_label: runtimeState.datasetMeta.dataset_label,
    required_columns: REQUIRED_COLUMNS,
    trained_at: runtimeState.datasetMeta.trained_at,
    contact_details: CONTACT_DETAILS,
    currentPath: '/',
    ...extra,
  };
}

function chatSystemPrompt() {
  return (
    'You are a helpful AI assistant inside a mall customer segmentation dashboard. ' +
    'Answer clearly and briefly. Base answers on the provided dashboard context when possible. ' +
    'Do not invent metrics or files. If the user asks about unavailable live details, say so plainly.'
  );
}

function chatContextSummary() {
  const segmentLines = runtimeState.clusterStats.map(
    (item) => `${item.name}: ${item.n} customers, avg income ${item.avg_income}k, avg score ${item.avg_score}`
  );
  return (
    `Dataset: ${runtimeState.datasetMeta.dataset_label}\n` +
    `Rows: ${runtimeState.df.length}\n` +
    `Silhouette: ${runtimeState.modelMetrics.silhouette}\n` +
    `Davies-Bouldin: ${runtimeState.modelMetrics.davies}\n` +
    `Calinski-Harabasz: ${runtimeState.modelMetrics.calinski}\n` +
    `Model variant: ${runtimeState.modelMetrics.model_variant}\n` +
    `Preprocessing: ${runtimeState.modelMetrics.preprocessor_variant}\n` +
    `Segments:\n- ${segmentLines.join('\n- ')}`
  );
}

function extractGroqText(payload) {
  const choices = payload?.choices || [];
  if (!choices.length) return '';
  const content = choices[0]?.message?.content;
  if (typeof content === 'string') return content.trim();
  if (Array.isArray(content)) {
    return content
      .filter((item) => item && item.type === 'text' && item.text)
      .map((item) => String(item.text))
      .join('\n')
      .trim();
  }
  return '';
}

async function callGroqChat(messages) {
  const apiKey = process.env.GROQ_API_KEY;
  if (!apiKey) {
    throw new Error('GROQ_API_KEY is not configured.');
  }

  const model = process.env.GROQ_MODEL || 'openai/gpt-oss-20b';
  const chatMessages = [
    { role: 'system', content: chatSystemPrompt() },
    { role: 'system', content: 'Dashboard context:\n' + chatContextSummary() },
    ...messages.slice(-CHAT_HISTORY_LIMIT).map((m) => ({
      role: m?.role === 'assistant' ? 'assistant' : 'user',
      content: String(m?.content ?? ''),
    })),
  ];

  const response = await fetch(GROQ_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
      Accept: 'application/json',
    },
    body: JSON.stringify({
      model,
      messages: chatMessages,
      temperature: 0.3,
    }),
    signal: AbortSignal.timeout(45000),
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Groq API error: ${detail}`);
  }

  const result = await response.json();
  const reply = extractGroqText(result);
  if (!reply) {
    throw new Error('The AI API returned an empty response.');
  }
  return reply;
}

// ── Page Routes ───────────────────────────────────────────────────────────────

app.get('/', (req, res) => {
  res.render(
    'index',
    dashboardContext({
      currentPath: '/',
      training_success: req.query.message || null,
      training_error: req.query.error || null,
    })
  );
});

app.post('/dataset/upload', (req, res, next) => {
  upload.single('dataset_file')(req, res, (err) => {
    if (err) {
      if (err.code === 'LIMIT_FILE_SIZE') {
        return res.redirect('/?error=' + encodeURIComponent('Uploaded file is too large. Please use a CSV under 10 MB.'));
      }
      return next(err);
    }

    const file = req.file;
    if (!file || !file.originalname) {
      return res.redirect('/?error=' + encodeURIComponent('Please choose a CSV file to upload.'));
    }

    if (!file.originalname.toLowerCase().endsWith('.csv')) {
      return res.redirect('/?error=' + encodeURIComponent('Only CSV files are supported.'));
    }

    try {
      const safeName = sanitizeFilename(file.originalname);
      const uploadPath = path.join(UPLOAD_DIR, `${timestampForFile()}_${safeName}`);
      const csvText = file.buffer.toString('utf-8');
      fs.writeFileSync(uploadPath, csvText, 'utf-8');

      runtimeState = trainAndPersist(csvText, safeName, uploadPath);
      const msg = `Dataset uploaded and dashboard updated with ${runtimeState.summary.total} rows.`;
      return res.redirect('/?message=' + encodeURIComponent(msg));
    } catch (error) {
      console.error('Dataset upload failed:', error);
      return res.redirect('/?error=' + encodeURIComponent(error.message || 'Failed to process dataset.'));
    }
  });
});

app.get('/customers', (req, res) => {
  const segFilter = String(req.query.segment || 'All');
  const searchId = String(req.query.search || '').trim();
  const page = Math.max(1, Number.parseInt(String(req.query.page || '1'), 10) || 1);

  let data = runtimeState.df;
  if (segFilter !== 'All') {
    data = data.filter((r) => r.Segment === segFilter);
  }
  if (searchId) {
    const parsedId = Number.parseInt(searchId, 10);
    if (!Number.isNaN(parsedId)) {
      data = data.filter((r) => r.CustomerID === parsedId);
    }
  }

  const totalMatching = data.length;
  const totalPages = Math.max(1, Math.ceil(totalMatching / MAX_CUSTOMERS_PER_PAGE));
  const safePage = Math.min(page, totalPages);
  const startIdx = (safePage - 1) * MAX_CUSTOMERS_PER_PAGE;
  const records = data.slice(startIdx, startIdx + MAX_CUSTOMERS_PER_PAGE);

  const uniqueSegments = Array.from(new Set(runtimeState.df.map((r) => r.Segment))).sort();
  const segmentsList = ['All', ...uniqueSegments];

  res.render('customers', {
    currentPath: '/customers',
    records,
    segments_list: segmentsList,
    active_segment: segFilter,
    search_query: searchId,
    segment_colors: runtimeState.segmentColors,
    segment_actions: runtimeState.segmentActions,
    total: totalMatching,
    page: safePage,
    totalPages,
    showingFrom: totalMatching ? startIdx + 1 : 0,
    showingTo: Math.min(startIdx + MAX_CUSTOMERS_PER_PAGE, totalMatching),
  });
});

app.get('/segments', (req, res) => {
  res.render('segments', {
    currentPath: '/segments',
    cluster_stats: runtimeState.clusterStats,
    segment_colors: runtimeState.segmentColors,
  });
});

app.get('/metrics', (req, res) => {
  res.render('metrics', {
    currentPath: '/metrics',
    metrics: runtimeState.modelMetrics,
    cluster_stats: runtimeState.clusterStats,
    segment_colors: runtimeState.segmentColors,
  });
});

app.get('/predict', (req, res) => {
  res.render('predict', {
    currentPath: '/predict',
    result: null,
    error: null,
    segment_colors: runtimeState.segmentColors,
    cluster_stats: runtimeState.clusterStats,
  });
});

app.post('/predict', (req, res) => {
  let result = null;
  let error = null;

  try {
    const age = Number.parseInt(String(req.body.age), 10);
    const gender = String(req.body.gender || 'Male');
    const income = Number.parseFloat(String(req.body.income));
    const score = Number.parseFloat(String(req.body.score));

    if (!Number.isFinite(age) || age < 1 || age > 100) {
      throw new Error('Age must be between 1 and 100.');
    }
    if (!Number.isFinite(income) || income < 0 || income > 300) {
      throw new Error('Income must be between 0 and 300k INR.');
    }
    if (!Number.isFinite(score) || score < 1 || score > 100) {
      throw new Error('Score must be between 1 and 100.');
    }

    result = predictCustomer(runtimeState, { age, gender, income, score });
  } catch (err) {
    error = err.message || 'Invalid prediction input.';
  }

  res.render('predict', {
    currentPath: '/predict',
    result,
    error,
    segment_colors: runtimeState.segmentColors,
    cluster_stats: runtimeState.clusterStats,
  });
});

app.get('/rfm', (req, res) => {
  const rfmStats = runtimeState.clusterStats.map((stat) => {
    const sub = runtimeState.df.filter((r) => r.Segment === stat.name);
    const n = sub.length;
    const highR = n ? Math.round((sub.filter((r) => r['Spending Score (1-100)'] >= 60).length / n) * 1000) / 10 : 0;
    const highF = n ? Math.round((sub.filter((r) => r.Age <= 30).length / n) * 1000) / 10 : 0;
    const highM = n ? Math.round((sub.filter((r) => r['Annual Income (k$)'] >= 70).length / n) * 1000) / 10 : 0;
    return {
      ...stat,
      high_r_pct: highR,
      high_f_pct: highF,
      high_m_pct: highM,
    };
  });

  res.render('rfm', {
    currentPath: '/rfm',
    rfm_stats: rfmStats,
    rfm_behavior: runtimeState.rfmBehavior,
    rfm_marketing: runtimeState.rfmMarketing,
    cluster_stats: runtimeState.clusterStats,
  });
});

app.get('/impact', (req, res) => {
  const total = runtimeState.df.length;
  const atRiskCount = runtimeState.df.filter((r) => r.Segment === 'At-Risk / Churn').length;
  const vipCount = runtimeState.df.filter((r) => r.Segment === 'VIP Customers').length;
  const vipPct = total ? Math.round((vipCount / total) * 1000) / 10 : 0;
  const atRiskPct = total ? Math.round((atRiskCount / total) * 1000) / 10 : 0;
  const wrongOfferCount = Math.max(total - vipCount, 0);
  const efficiencyWastePct = total ? Math.round((wrongOfferCount / total) * 1000) / 10 : 0;

  let totalRev = 0;
  const segRevSums = {};
  for (const r of runtimeState.df) {
    const rev = (r['Annual Income (k$)'] * r['Spending Score (1-100)']) / 100;
    totalRev += rev;
    segRevSums[r.Segment] = (segRevSums[r.Segment] || 0) + rev;
  }

  const segRev = {};
  for (const stat of runtimeState.clusterStats) {
    segRev[stat.name] = totalRev ? Math.round(((segRevSums[stat.name] || 0) / totalRev) * 1000) / 10 : 0;
  }

  res.render('impact', {
    currentPath: '/impact',
    biz_impacts: runtimeState.bizImpacts,
    cluster_stats: runtimeState.clusterStats,
    at_risk_count: atRiskCount,
    at_risk_pct: atRiskPct,
    vip_count: vipCount,
    vip_pct: vipPct,
    wrong_offer_count: wrongOfferCount,
    efficiency_waste_pct: efficiencyWastePct,
    seg_rev: segRev,
    total,
    pred_ms: runtimeState.modelMetrics.pred_ms ?? 0,
    pred_per_sec: runtimeState.modelMetrics.pred_per_sec ?? 0,
    model_variant: runtimeState.modelMetrics.model_variant,
    feature_count: runtimeState.modelMetrics.feature_count,
    trained_at: runtimeState.datasetMeta.trained_at,
  });
});

// ── JSON API Routes ───────────────────────────────────────────────────────────

app.get('/healthz', (_req, res) => {
  res.status(200).json({ status: 'ok' });
});

app.get('/api/scatter', (_req, res) => {
  res.json(runtimeState.scatterPayload);
});

app.get('/api/stats', (_req, res) => {
  res.json({
    total: runtimeState.summary.total,
    segments: runtimeState.clusterStats,
    avg_income: runtimeState.summary.avgIncome,
    avg_score: runtimeState.summary.avgScore,
    avg_age: runtimeState.summary.avgAge,
    female_pct: runtimeState.summary.femalePct,
    dataset_label: runtimeState.datasetMeta.dataset_label,
    trained_at: runtimeState.datasetMeta.trained_at,
  });
});

app.post('/api/chat', async (req, res) => {
  try {
    const messages = req.body?.messages || [];
    if (!Array.isArray(messages) || messages.length === 0) {
      return res.status(400).json({ error: 'Please send at least one chat message.' });
    }
    const reply = await callGroqChat(messages);
    return res.json({ reply });
  } catch (error) {
    return res.status(400).json({ error: error.message || 'Chat request failed.' });
  }
});

// ── Error Handler ─────────────────────────────────────────────────────────────

app.use((err, req, res, _next) => {
  console.error('Unhandled application error:', err);
  if (req.path.startsWith('/api/')) {
    return res.status(500).json({ error: 'Something went wrong while loading the dashboard. Please retry.' });
  }
  if (req.path === '/') {
    return res.status(500).render(
      'index',
      dashboardContext({
        total: 0,
        avg_income: 0,
        avg_score: 0,
        avg_age: 0,
        female_pct: 0,
        cluster_stats: [],
        trained_at: null,
        training_success: null,
        training_error: 'Something went wrong while loading the dashboard. Please retry.',
      })
    );
  }
  return res.redirect('/?error=' + encodeURIComponent('Something went wrong while loading the dashboard. Please retry.'));
});

const server = app.listen(PORT, '0.0.0.0', () => {
  console.log('\n' + '='.repeat(50));
  console.log('  Mall Customer Segmentation - Dashboard');
  console.log(`  Server listening on http://0.0.0.0:${PORT}`);
  console.log('='.repeat(50) + '\n');
});

for (const signal of ['SIGTERM', 'SIGINT']) {
  process.on(signal, () => {
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 5000).unref();
  });
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const workflow = await readFile(
  new URL('../workflows/assign-issue.yml', import.meta.url),
  'utf8',
);
const lines = workflow.split('\n');

const readBlock = (start, marker) => {
  const markerIndex = lines.findIndex(
    (line, index) => index > start && line.trim() === marker,
  );
  assert.notEqual(markerIndex, -1, `expected "${marker}" in assign-issue.yml`);
  const block = lines.slice(markerIndex + 1);
  const indent = block.find((line) => line.trim() !== '').match(/^ */)[0];
  const end = block.findIndex((line) => line.trim() !== '' && !line.startsWith(indent));
  return block
    .slice(0, end === -1 ? undefined : end)
    .map((line) => line.slice(indent.length))
    .join('\n');
};
const indexOfLine = (text) => {
  const index = lines.findIndex((line) => line.trim() === text);
  assert.notEqual(index, -1, `expected "${text}" in assign-issue.yml`);
  return index;
};
const jobText = (job) => {
  const start = indexOfLine(`${job}:`);
  const end = lines.findIndex((line, index) => index > start && /^ {2}[\w-]+:$/.test(line));
  return lines.slice(start, end === -1 ? undefined : end).join('\n');
};

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const loadScript = (step) =>
  new AsyncFunction(
    'github',
    'context',
    'core',
    'process',
    readBlock(indexOfLine(`- name: ${step}`), 'script: |'),
  );
const envOf = (job, name) => {
  const match = jobText(job).match(new RegExp(`^ {10}${name}: '([^']*)'$`, 'm'));
  assert.ok(match, `expected ${name} in the ${job} job`);
  return match[1];
};

// Evaluates a job-level "if" as JavaScript. This covers only the operators and
// functions that assign-issue.yml uses, with GitHub's case-insensitive
// contains() and startsWith().
const gateOf = (job) => {
  const lower = (value) => (typeof value === 'string' ? value.toLowerCase() : value);
  const contains = (list, value) =>
    Array.isArray(list)
      ? list.map(lower).includes(lower(value))
      : String(list ?? '').toLowerCase().includes(lower(value));
  const startsWith = (text, prefix) => String(text ?? '').toLowerCase().startsWith(lower(prefix));
  const source = readBlock(indexOfLine(`${job}:`), 'if: >-')
    .replace(/github(?:\.\w+)+(?:\.\*\.\w+|\[0\])?/g, (path) =>
      path
        .replace(/\.\*\.(\w+)$/, '%$1')
        .replaceAll('.', '?.')
        .replace('[0]', '?.[0]')
        .replace(/^(.*)%(\w+)$/, '($1 ?? []).map((item) => item.$2)'),
    );
  const evaluate = new Function('github', 'contains', 'startsWith', 'fromJSON', `return (${source});`);
  return (github) => Boolean(evaluate(github, contains, startsWith, JSON.parse));
};

const ALICE = { login: 'Alice', id: 101, type: 'User' };
const BOB = { login: 'bob', id: 102, type: 'User' };
const REPORTER = { login: 'reporter', id: 103, type: 'User' };
const OWNER = { login: 'hydai', id: 2776756, type: 'User' };
const BOT = { login: 'github-actions[bot]', id: 41898282, type: 'Bot' };
const REPO_URL = 'https://api.github.com/repos/WasmEdge/WasmEdge';

const makeIssue = (overrides = {}) => ({
  number: 1,
  state: 'open',
  user: REPORTER,
  labels: [{ name: 'bug' }, { name: 'help wanted' }],
  assignees: [],
  ...overrides,
});
const makePull = (overrides = {}) => ({
  number: 50,
  state: 'open',
  user: BOB,
  closed_at: null,
  pull_request: {},
  repository_url: REPO_URL,
  ...overrides,
});
const linkedEvent = (issue) => ({ event: 'cross-referenced', source: { type: 'issue', issue } });

// Keeps issues in memory and changes them the way the REST API would.
const makeGitHub = ({
  issues = [makeIssue()], timelines = {}, overrides = {}, remaining = 1000,
  getByUsername, pageCount = 1,
} = {}) => {
  const people = [ALICE, BOB, REPORTER, OWNER];
  const writes = [];
  const find = (number) => issues.find((issue) => issue.number === number);
  const rest = {
    get: async ({ issue_number }) => ({ data: structuredClone(find(issue_number)) }),
    listForRepo: async ({ assignee, creator }) =>
      structuredClone(
        issues.filter(
          (issue) =>
            issue.state === 'open' &&
            (!creator || issue.user.login === creator) &&
            (!assignee ||
              issue.assignees.some(
                ({ login }) => assignee === '*' || login.toLowerCase() === assignee.toLowerCase(),
              )),
        ),
      ),
    listEventsForTimeline: async ({ issue_number }) =>
      structuredClone(timelines[issue_number] ?? []),
    addAssignees: async ({ issue_number, assignees }) => {
      writes.push(['assign', issue_number, ...assignees]);
      const issue = find(issue_number);
      issue.assignees.push(...people.filter(({ login }) => assignees.includes(login)));
      return { data: structuredClone(issue) };
    },
    removeAssignees: async ({ issue_number, assignees }) => {
      writes.push(['unassign', issue_number, ...assignees]);
      const issue = find(issue_number);
      issue.assignees = issue.assignees.filter(({ login }) => !assignees.includes(login));
      return { data: structuredClone(issue) };
    },
    createComment: async ({ issue_number, body }) => {
      writes.push(['comment', issue_number, body]);
      return { data: {} };
    },
    ...overrides,
  };
  return {
    writes,
    issues,
    github: {
      rest: {
        issues: rest,
        users: {
          getByUsername: getByUsername ?? (async ({ username }) => ({
            data: people.find((user) => user.login === username),
          })),
        },
      },
      paginate: async (endpoint, params, map) => {
        const headers = { 'x-ratelimit-remaining': String(remaining) };
        const data = await endpoint(params);
        return Array.from({ length: pageCount }, () => map({ data, headers })).flat();
      },
    },
  };
};

const makeEvent = (job, body, { actor, issue }) => ({
  event_name: 'issue_comment',
  event: { action: 'created', issue: structuredClone(issue), comment: { body, user: actor } },
});

// Runs a comment through the job gate and, when it passes, through the script.
const comment = async (job, step, env, body, {
  actor = ALICE, payloadIssue, direct = false, eventName = 'issue_comment', ...options
} = {}) => {
  const fake = makeGitHub(options);
  const event = makeEvent(job, body, { actor, issue: payloadIssue ?? fake.issues[0] });
  const started = direct || gateOf(job)(event);
  const logs = [];
  if (started) {
    const log = (message) => logs.push(message);
    await loadScript(step)(
      fake.github,
      { eventName, repo: { owner: 'WasmEdge', repo: 'WasmEdge' }, payload: event.event },
      { info: log, warning: log },
      { env },
    );
  }
  return { started, logs, writes: fake.writes, issues: fake.issues };
};

const claimEnv = {
  OWNER_USER_IDS: envOf('claim-issue', 'OWNER_USER_IDS'),
  CLAIM_LABEL: envOf('claim-issue', 'CLAIM_LABEL'),
  CLAIM_DAYS: envOf('claim-issue', 'CLAIM_DAYS'),
};
const claim = (options = {}) =>
  comment('claim-issue', 'Claim issue', claimEnv, options.body ?? '/assign', options);
const assertClaimed = (result, message) => {
  assert.deepEqual(result.writes[0], ['assign', 1, 'Alice'], message);
  assert.equal(result.writes.length, 2, message);
  assert.match(result.writes[1][2], /^Assigned this issue to @Alice/, message);
};
const assertIgnored = (result, started, message) => {
  assert.equal(result.started, started, message);
  assert.deepEqual(result.writes, [], message);
};

test('keeps claims apart from the maintainer queue and blocks unauthorized egress', () => {
  const job = jobText('claim-issue');
  assert.match(job, /^ {6}group: wasmedge-claim-issue$/m);
  assert.match(jobText('assign-issue'), /^ {6}group: wasmedge-assign-issue$/m);
  assert.match(job, /^ {4}permissions:\n {6}issues: write\n(?: {6}#.*\n)* {6}pull-requests: read\n {4}runs-on/m);
  assert.match(job, /^ {10}egress-policy: block\n {10}allowed-endpoints: >\n {12}api\.github\.com:443$/m);
});

test('isolates comment data from scripts and keeps checkout out of write jobs', async () => {
  assert.doesNotMatch(workflow, /^(?: +run:|.*actions\/checkout@|.*pull_request_target:)/m);
  assert.match(workflow, /^permissions: \{\}$/m);
  for (const step of ['Assign contributor', 'Claim issue', 'Unassign contributor', 'Release expired claims']) {
    const script = readBlock(indexOfLine(`- name: ${step}`), 'script: |');
    assert.ok(!script.includes('${{'), step);
    assert.doesNotMatch(script, /\b(?:eval|Function|require|exec)\s*\(/, step);
  }
  for (const job of ['assign-issue', 'claim-issue', 'unassign-issue', 'release-expired-claims']) {
    const permissions = readBlock(indexOfLine(`${job}:`), 'permissions:')
      .split('\n').filter((line) => !line.startsWith('#'));
    const expected = ['issues: write'];
    if (job === 'claim-issue' || job === 'release-expired-claims') {
      expected.push('pull-requests: read');
    }
    assert.deepEqual(permissions, expected, job);
  }
  const checks = await readFile(new URL('../workflows/issue-workflow-checks.yml', import.meta.url), 'utf8');
  assert.match(checks, /^permissions:\n  contents: read\n\njobs:/m);
  assert.match(checks, /^ +persist-credentials: false$/m);
  assert.doesNotMatch(checks, /pull_request_target:|: write\b/);
});

test('uses the same label in the job gate and in the script', () => {
  assert.ok(
    readBlock(indexOfLine('claim-issue:'), 'if: >-').includes(
      `contains(github.event.issue.labels.*.name, '${claimEnv.CLAIM_LABEL}')`,
    ),
  );
});

test('assigns a contributor who claims an eligible issue', async () => {
  for (const body of ['/assign', '/Assign @alice', '/assign \r\n\r\nI will add a test first.']) {
    assertClaimed(await claim({ body }), body);
  }
});

test('lets reporters claim their own eligible issues', async () => {
  for (const body of ['/assign', '/assign @alice']) {
    assertClaimed(await claim({ body, issues: [makeIssue({ user: ALICE })] }), body);
  }
});

test('starts no job for a claim that the payload already rules out', async () => {
  const cases = {
    'pull request': makeIssue({ pull_request: {} }),
    closed: makeIssue({ state: 'closed' }),
    assigned: makeIssue({ assignees: [BOB] }),
    'no label': makeIssue({ labels: [{ name: 'bug' }] }),
  };
  for (const [name, issue] of Object.entries(cases)) {
    assertIgnored(await claim({ issues: [issue] }), false, name);
  }
  assertIgnored(await claim({ actor: BOT }), false, 'bot');
  assertIgnored(await claim({ actor: OWNER }), false, 'owner');
  assertIgnored(await claim({ body: 'Can I /assign this?' }), false, 'mid-text');
});

test('ignores commands that are not a claim for oneself', async () => {
  for (const body of ['/assign @bob', '/assign alice', '/assigned', '/assign-me']) {
    assertIgnored(await claim({ body }), true, body);
  }
});

test('rechecks the live issue after waiting in the queue', async () => {
  const cases = {
    closed: makeIssue({ state: 'closed' }),
    assigned: makeIssue({ assignees: [BOB] }),
    'label removed': makeIssue({ labels: [] }),
  };
  for (const [name, issue] of Object.entries(cases)) {
    assertIgnored(await claim({ issues: [issue], payloadIssue: makeIssue() }), true, name);
  }
});

test('gives the issue to the first of two queued claims', async () => {
  const issues = [makeIssue()];
  const payloadIssue = makeIssue();
  assertClaimed(await claim({ issues, payloadIssue }));
  assertIgnored(await claim({ issues, payloadIssue, actor: BOB }), true);
});

test('allows one open issue per contributor and does not count pull requests', async () => {
  const other = makeIssue({ number: 2, assignees: [ALICE] });
  assertIgnored(await claim({ issues: [makeIssue(), other] }), true);
  assertClaimed(await claim({ issues: [makeIssue(), { ...other, state: 'closed' }] }));
  assertClaimed(await claim({ issues: [makeIssue(), { ...other, pull_request: {} }] }));
});

test('does not let a contributor claim an issue again after being unassigned', async () => {
  const unassigned = (assignee) => ({ 1: [{ event: 'unassigned', assignee }] });
  assertIgnored(await claim({ timelines: unassigned(ALICE) }), true);
  assertClaimed(await claim({ timelines: unassigned(BOB) }));
});

test("does not let a claim take over another contributor's open pull request", async () => {
  const timelines = (pull) => ({ 1: [linkedEvent(pull)] });
  assertIgnored(await claim({ timelines: timelines(makePull()) }), true);
  for (const pull of [
    makePull({ user: ALICE }),
    makePull({ state: 'closed' }),
    makePull({ pull_request: undefined }),
    makePull({ repository_url: 'https://api.github.com/repos/bob/WasmEdge' }),
  ]) {
    assertClaimed(await claim({ timelines: timelines(pull) }));
  }
});

test('ignores a claim by a contributor whose open pull request is for something else', async () => {
  const pull = makePull({ user: ALICE, assignees: [] });
  const claimWith = (item, timeline = []) =>
    claim({ issues: [makeIssue(), item], timelines: { 1: timeline } });
  for (const draft of [false, true]) {
    assertIgnored(await claimWith({ ...pull, draft }), true, `draft: ${draft}`);
    assertClaimed(
      await claimWith({ ...pull, draft }, [linkedEvent({ ...pull, draft })]),
      `linked, draft: ${draft}`,
    );
  }
  assertClaimed(await claimWith({ ...pull, state: 'closed' }), 'closed');
  assertClaimed(await claimWith({ ...pull, user: BOB }), 'by someone else');
  assertClaimed(await claimWith(makeIssue({ number: 2, user: ALICE })), 'an issue');
});

test('stays silent when GitHub refuses the assignee', async () => {
  const result = await claim({
    overrides: { addAssignees: async () => ({ data: makeIssue() }) },
  });
  assert.deepEqual(result.writes, []);
  assert.match(result.logs[0], /did not allow Alice/);
});

test('steps back when a maintainer assigns someone else at the same time', async () => {
  const issue = makeIssue();
  const addAssignees = async () => {
    issue.assignees = [BOB, ALICE];
    return { data: structuredClone(issue) };
  };
  const result = await claim({ issues: [issue], overrides: { addAssignees } });
  assert.deepEqual(issue.assignees, [BOB]);
  assert.deepEqual(result.writes, [['unassign', 1, 'Alice']]);
});

test('steps back when a maintainer assigns the contributor another issue at the same time', async () => {
  let calls = 0;
  const listForRepo = async ({ creator }) => {
    if (creator) {
      return [];
    }
    calls += 1;
    const own = makeIssue({ assignees: [ALICE] });
    return calls === 1 ? [] : [own, makeIssue({ number: 2, assignees: [ALICE] })];
  };
  const result = await claim({ overrides: { listForRepo } });
  assert.deepEqual(result.writes, [
    ['assign', 1, 'Alice'],
    ['unassign', 1, 'Alice'],
  ]);
});

test('undoes a claim that cannot be checked or announced', async () => {
  const fail = async () => {
    throw new Error('Server Error');
  };
  let calls = 0;
  const listForRepo = async ({ creator }) => {
    if (creator) {
      return [];
    }
    calls += 1;
    return calls === 1 ? [] : fail();
  };
  for (const overrides of [{ listForRepo }, { createComment: fail }]) {
    const issues = [makeIssue()];
    await assert.rejects(claim({ issues, overrides }), /Server Error/);
    assert.deepEqual(issues[0].assignees, []);
  }
});

test('rechecks eligibility after the conflict scans', async () => {
  for (const changed of [{ labels: [] }, { state: 'closed' }, { assignees: [BOB] }]) {
    const reads = [makeIssue(), makeIssue(changed)];
    const get = async () => ({ data: reads.shift() });
    assertIgnored(await claim({ overrides: { get } }), true);
    assert.equal(reads.length, 0);
  }
});

test('does not roll back an assignment to a different account', async () => {
  const issue = makeIssue();
  const replacement = { ...ALICE, id: BOB.id };
  const createComment = async () => {
    issue.assignees = [replacement];
    throw new Error('Server Error');
  };
  await assert.rejects(claim({ issues: [issue], overrides: { createComment } }), /confirm the assignee/);
  assert.deepEqual(issue.assignees, [replacement]);
});

test('fails the run without a reply when the API fails', async () => {
  const get = async () => {
    throw new Error('Server Error');
  };
  await assert.rejects(claim({ overrides: { get } }), /Server Error/);
});

const unassignEnv = { OWNER_USER_IDS: envOf('unassign-issue', 'OWNER_USER_IDS') };
const unassign = (body, options = {}) =>
  comment('unassign-issue', 'Unassign contributor', unassignEnv, body, {
    issues: [makeIssue({ assignees: [ALICE] })],
    ...options,
  });

test('lets an assignee release their own issue', async () => {
  for (const body of ['/unassign', '/Unassign @alice', '/unassign\n\nNo time, sorry.']) {
    const result = await unassign(body);
    assert.deepEqual(result.issues[0].assignees, [], body);
    assert.equal(result.writes.length, 2, body);
    assert.match(result.writes[1][2], /^Unassigned @Alice from this issue\.$/, body);
  }
});

test('lets an owner release any assignee', async () => {
  const result = await unassign('/unassign @alice', { actor: OWNER });
  assert.deepEqual(result.issues[0].assignees, []);
  assert.deepEqual(result.writes[1], ['comment', 1, 'Unassigned @Alice from this issue.']);
});

test('ignores /unassign from anyone else', async () => {
  assertIgnored(await unassign('/unassign @alice', { actor: BOB }), false);
  assertIgnored(await unassign('/unassign', { actor: BOB }), false);
  assertIgnored(await unassign('/unassign', { issues: [makeIssue({ assignees: [ALICE], pull_request: {} })] }), false);
});

test('does not let an assignee release someone else', async () => {
  const issues = [makeIssue({ assignees: [ALICE, BOB] })];
  assertIgnored(await unassign('/unassign @bob', { issues }), true);
});

test('explains a failed /unassign to owners only', async () => {
  const body = async (...args) => (await unassign(...args)).writes.map((write) => write[2]);
  assert.deepEqual(await body('/unassign alice', { actor: OWNER }), [
    '@hydai, use `/unassign @username`, or `/unassign` to release your own issue.',
  ]);
  assert.deepEqual(await body('/unassign @bob', { actor: OWNER }), [
    '@hydai, `@bob` is not assigned to this issue.',
  ]);
  assert.deepEqual(await body('/unassign alice'), []);
  assert.deepEqual(await body('/unassigned', { actor: OWNER }), []);
});

test('does not start the /assign jobs for /unassign', () => {
  const issue = makeIssue();
  for (const actor of [ALICE, OWNER]) {
    for (const job of ['assign-issue', 'claim-issue']) {
      assert.equal(gateOf(job)(makeEvent(job, '/unassign', { actor, issue })), false);
    }
  }
});

const DAY = 24 * 60 * 60 * 1000;
const daysAgo = (days) => new Date(Date.now() - days * DAY).toISOString();
const announcement = (days, body, user = BOT) => {
  const created_at = daysAgo(days);
  return { event: 'commented', id: 99, user, body, created_at, updated_at: created_at };
};
const claimedAt = (days, { user = BOT, id = ALICE.id, length = 7 } = {}) => [
  { event: 'assigned', actor: BOT, assignee: ALICE, created_at: daysAgo(days) },
  announcement(days, `Assigned this issue to @Alice.\n\n<!-- wasmedge-claim user=${id} days=${length} -->`, user),
];
const sweep = async (timeline, options = {}) => {
  const issues = options.issues ?? [makeIssue({ assignees: [ALICE] })];
  const fake = makeGitHub({ issues, timelines: { 1: timeline }, ...options });
  const failures = [];
  await loadScript('Release expired claims')(
    fake.github,
    { eventName: options.eventName ?? 'schedule', repo: { owner: 'WasmEdge', repo: 'WasmEdge' }, payload: {} },
    { error: () => {}, setFailed: (message) => failures.push(message) },
    { env: {} },
  );
  return { writes: fake.writes, failures };
};
const kinds = ({ writes }) => writes.map(([kind, number]) => `${kind} #${number}`);

test('announces the deadline and leaves a marker that the sweep understands', async () => {
  const { writes } = await claim();
  const body = writes[1][2];
  assert.ok(body.includes(daysAgo(-7).slice(0, 10)));
  assert.ok(body.includes('<!-- wasmedge-claim user=101 days=7 -->'));
  const timeline = (days) => [
    { event: 'assigned', actor: BOT, assignee: ALICE, created_at: daysAgo(days) },
    announcement(days, body),
  ];
  assert.deepEqual(kinds(await sweep(timeline(6.9))), []);
  assert.deepEqual(kinds(await sweep(timeline(7.1))), ['unassign #1', 'comment #1']);
});

test('makes permanent claims when CLAIM_DAYS is 0', async () => {
  const result = await comment(
    'claim-issue',
    'Claim issue',
    { ...claimEnv, CLAIM_DAYS: '0' },
    '/assign',
  );
  assert.equal(result.writes[1][2], 'Assigned this issue to @Alice.');
});

test('runs the sweep only on schedule or by hand, and no command job then', () => {
  const gate = jobText('release-expired-claims').match(/^ {4}if: (.*)$/m)[1];
  assert.equal(
    gate,
    "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'",
  );
  for (const job of ['assign-issue', 'claim-issue', 'unassign-issue']) {
    assert.equal(gateOf(job)({ event_name: 'schedule', event: {} }), false, job);
  }
});

test('checks identities and event types independently of the job gates', async () => {
  for (const options of [
    { actor: BOT },
    { actor: { ...ALICE, id: undefined } },
    { eventName: 'pull_request' },
    { payloadIssue: makeIssue({ pull_request: {} }) },
    { overrides: { get: async () => ({ data: makeIssue({ pull_request: {}, assignees: [ALICE] }) }) } },
  ]) {
    assertIgnored(await claim({ ...options, direct: true }), true);
    assertIgnored(await unassign('/unassign', { ...options, direct: true }), true);
  }
  assertIgnored(await claim({ direct: true, actor: OWNER }), true);
  assertIgnored(await claim({ getByUsername: async () => ({ data: BOB }) }), true);
  assertIgnored(await unassign('/unassign', { actor: { ...ALICE, id: BOB.id }, direct: true }), true);
  assert.deepEqual(kinds(await sweep(claimedAt(10), { eventName: 'issue_comment' })), []);
});

test('keeps free-form comment text out of API writes and logs', async () => {
  const text = 'review-note-${{ github.actor }}-`example`';
  for (const result of [await claim({ body: `/assign\n${text}` }), await unassign(`/unassign\n${text}`)]) {
    assert.equal(result.writes.length, 2);
    assert.ok(!JSON.stringify([result.writes, result.logs]).includes(text));
  }
  assertIgnored(await claim({ body: `/assign ${text}` }), true);
  assertIgnored(await unassign(`/unassign ${text}`), true);
});

test('stops on a low API balance or excessive pagination before writing', async () => {
  for (const options of [{ remaining: 1 }, { remaining: 'unknown' }, { pageCount: 21 }]) {
    const issue = makeIssue();
    await assert.rejects(claim({ ...options, issues: [issue] }), /budget exhausted/);
    assert.deepEqual(issue.assignees, []);
  }
  await assert.rejects(sweep(claimedAt(10), { remaining: 99 }), /budget exhausted/);
});

test('repeating a sweep does not release or announce the same claim twice', async () => {
  const issues = [makeIssue({ assignees: [ALICE] })];
  const timeline = claimedAt(30);
  assert.deepEqual(kinds(await sweep(timeline, { issues, eventName: 'workflow_dispatch' })),
    ['unassign #1', 'comment #1']);
  assert.deepEqual(kinds(await sweep(timeline, { issues })), []);
});

test('does not release claims with uncertain provenance or incomplete PR data', async () => {
  const [assignment, marker] = claimedAt(30);
  for (const timeline of [
    [{ ...assignment, actor: OWNER }, marker],
    [assignment, { ...marker, user: { ...BOT, id: BOB.id } }],
    [assignment, { ...marker, updated_at: daysAgo(5) }],
    [assignment, { ...marker, id: undefined }],
    [assignment, marker, linkedEvent(undefined)],
    [assignment, marker, linkedEvent(makePull({ user: ALICE, state: 'closed' }))],
    [assignment, marker, linkedEvent(makePull({ user: undefined }))],
  ]) {
    assert.deepEqual(kinds(await sweep(timeline)), []);
  }
});

test('rechecks the issue and announcement immediately before release', async () => {
  const old = claimedAt(20);
  for (const next of [
    [...old, linkedEvent(makePull({ user: ALICE }))],
    [...old, { ...old[0], actor: OWNER }],
    [old[0], { ...old[1], id: 100 }],
  ]) {
    const reads = [old, next];
    const overrides = { listEventsForTimeline: async () => reads.shift() };
    assert.deepEqual(kinds(await sweep(old, { overrides })), []);
    assert.equal(reads.length, 0);
  }
  for (const assignees of [[], [BOB], [{ ...ALICE, id: BOB.id }]]) {
    const get = async () => ({ data: makeIssue({ assignees }) });
    assert.deepEqual(kinds(await sweep(old, { overrides: { get } })), []);
  }
});

test('never expires an assignment that is not an announced claim', async () => {
  const [assigned] = claimedAt(400);
  const cases = {
    'maintainer assignment': [assigned],
    'marker posted by a contributor': claimedAt(400, { user: BOB }),
    'marker of another contributor': claimedAt(400, { id: BOB.id }),
    'claim that a maintainer turned into an assignment': [
      ...claimedAt(400),
      { event: 'unassigned', assignee: ALICE, created_at: daysAgo(390) },
      { event: 'assigned', assignee: ALICE, created_at: daysAgo(390) },
    ],
  };
  for (const [name, timeline] of Object.entries(cases)) {
    assert.deepEqual(kinds(await sweep(timeline)), [], name);
  }
});

test('ignores a stale assignee or a reassignment in the same second', async () => {
  const timeline = claimedAt(20);
  const created_at = timeline[1].created_at;
  timeline.push({ event: 'unassigned', assignee: ALICE, created_at });
  assert.deepEqual(kinds(await sweep(timeline)), []);
  timeline.push({ event: 'assigned', assignee: ALICE, created_at });
  assert.deepEqual(kinds(await sweep(timeline)), []);
});

test('does not announce a release when GitHub keeps the assignee', async () => {
  const removeAssignees = async () => ({ data: makeIssue({ assignees: [ALICE] }) });
  const result = await sweep(claimedAt(20), { overrides: { removeAssignees } });
  assert.deepEqual(result.writes, []);
  assert.deepEqual(result.failures, ['Failed to process 1 issue(s).']);
});

test('keeps a claim while its pull request is open and restarts the clock when it closes', async () => {
  assert.match(jobText('release-expired-claims'), /^ {6}pull-requests: read$/m);
  const withPull = (overrides) => [
    ...claimedAt(40),
    linkedEvent(makePull({ user: ALICE, ...overrides })),
  ];
  assert.deepEqual(kinds(await sweep(withPull())), []);
  assert.deepEqual(kinds(await sweep(withPull({ state: 'closed', closed_at: daysAgo(5) }))), []);
  const released = ['unassign #1', 'comment #1'];
  assert.deepEqual(kinds(await sweep(withPull({ state: 'closed', closed_at: daysAgo(20) }))), released);
  assert.deepEqual(kinds(await sweep(withPull({ user: BOB }))), released);
});

test('uses the length that the claim was made with', async () => {
  assert.deepEqual(kinds(await sweep(claimedAt(20, { length: 30 }))), []);
  assert.deepEqual(kinds(await sweep(claimedAt(31, { length: 30 }))), ['unassign #1', 'comment #1']);
});

test('continues with the other issues when one fails, and fails the run', async () => {
  const issues = [
    makeIssue({ number: 9, assignees: [ALICE] }),
    makeIssue({ assignees: [ALICE] }),
    makeIssue({ number: 7, assignees: [ALICE], pull_request: {} }),
  ];
  const listEventsForTimeline = async ({ issue_number }) => {
    if (issue_number !== 1) {
      throw new Error('Server Error');
    }
    return claimedAt(20);
  };
  const result = await sweep([], { issues, overrides: { listEventsForTimeline } });
  assert.deepEqual(kinds(result), ['unassign #1', 'comment #1']);
  assert.deepEqual(result.failures, ['Failed to process 1 issue(s).']);
});

test('does not let the same contributor claim again after an expiry', async () => {
  const timelines = {
    1: [...claimedAt(20), { event: 'unassigned', assignee: ALICE, created_at: daysAgo(6) }],
  };
  assertIgnored(await claim({ timelines }), true);
});

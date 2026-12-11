# AI and Data Science for Corporate Finance

A study guide for financial planning and analysis (FP&A), applied AI and data science interviews. Includes a public-company analysis, behavioural and technical questions, corporate finance fundamentals, and six worked business cases.

**Evidence convention:** Public company information is based on the dated sources linked below. Interview answers and project examples are illustrative; adapt them to your verified professional experience. The six business cases use synthetic data and are not an employer's actual interview assessment. All figures are educational examples unless identified as public financial disclosures.

## Study plan

| Section | Suggested time | Focus |
|---|---:|---|
| [1. Company analysis and finance context](#1-company-analysis-and-finance-context) | 30 min | Business models, financial performance and financial drivers |
| [2. Hiring-manager questions and answers](#2-hiring-manager-questions-and-answers) | 50 min | Motivation, leadership and project examples |
| [3. Technical and financial question bank](#3-technical-and-financial-question-bank) | 35 min | Forecasting, financial impact, AI controls and scaling |
| [4. Corporate finance crash course](#4-corporate-finance-crash-course) | 60 min | P&L, price-volume-mix, cash, ROI and Excel |
| [5. Business case playbook and six worked cases](#5-business-case-playbook-and-six-worked-cases) | 90 min | Financial diagnosis, AI solutions and presentation |
| [6. Case defence, senior leadership and final rehearsal](#6-case-defence-senior-leadership-and-final-rehearsal) | 30 min | Executive judgement, challenges and review |

**Case index:** [P&L profitability](#case-1-growing-sales-falling-profitability) · [Commercial investment](#case-2-allocate-commercial-investment) · [AI reporting](#case-3-automate-finance-narrative-reporting-with-ai) · [Working capital](#case-4-release-working-capital-without-harming-supply) · [Forecast evaluation](#case-5-select-an-ai-forecast-for-planning) · [Global AI portfolio](#case-6-ambiguous-executive-request-global-finance-ai-portfolio).

## 1. Company analysis and finance context

### How finance interviews may be structured

A finance and data science assessment may combine a discussion of motivation and relevant experience with a time-limited business case. The assessment can test how a candidate frames an ambiguous problem, checks the data, quantifies the financial outcome, makes a recommendation and explains uncertainty. The exact format varies by employer.

### What Galderma does

Galderma is a Swiss-listed, dermatology-focused business operating across roughly 90 countries. Its integrated strategy combines injectable treatments, clinically oriented skincare and prescription therapies. Know how each business makes money.

| **Category**            | **Recognise these products**                                                             | **Drivers and finance implications**                                                                                                        |
|-------------------------|------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| Injectable Aesthetics   | Dysport and Relfydess (neuromodulators); Restylane and Sculptra (fillers/biostimulators) | Practitioner adoption, treatment frequency, price, procedure demand, market access and launches. Discretionary spending can affect volumes. |
| Dermatological Skincare | Cetaphil, Alastin; proposed addition ZO Skin Health                                      | Consumer sell-through, distribution and channel mix, promotion, repeat purchase, inventory and premium product positioning.                 |
| Therapeutic Dermatology | Nemluvio (nemolizumab), Aklief, Epiduo, Soolantra, Oracea                                | Eligible patients, prescriber adoption, access, adherence, reimbursement, rebates, royalties, payer policies and competition.               |

**Competitive context (illustrative, not market-share rankings).** AbbVie’s Botox competes in neuromodulators; other aesthetics firms include Merz. In skincare, CeraVe and La Roche-Posay illustrate the strong competition from clinically positioned brands. In atopic dermatitis, established therapies such as Dupixent compete for some of the treated population. The segments differ by indication, geography, channel and customer. Do not assume every listed brand is a direct substitute for every Galderma product. [S11](https://www.galderma.com/annual-report-2025)

Think of three different routes to revenue. For a prescription therapy, start with eligible patients, then ask how many have access, start treatment and continue. For skincare, start with retailers, their customers and the products they actually sell. For injectables, start with clinics, practitioners and the number of treatments. Each route needs different forecast inputs. Finance then translates demand into net sales, product costs and profit.

### Published financial performance (FY 2025 and 2026 disclosures)

| **Measure**                                      | **Figure**       |
|--------------------------------------------------|------------------|
| FY 2025 net sales                                | USD 5.207bn      |
| FY 2025 Core EBITDA                              | USD 1.211bn      |
| FY 2025 reported Core EBITDA margin (calculated) | 23.3%            |
| H1 2026 net sales                                | USD 3.134bn      |
| H1 2026 Core EBITDA / margin                     | USD 802m / 25.6% |
| H1 2026 Core EBITDA growth (constant currency)   | 42.8%            |
| 9M 2026 net sales                                | USD 4.765bn      |
| 9M sales growth (constant currency)              | 25.1%            |
| 9M Injectable Aesthetics growth (CC)             | 13.2%            |
| 9M Skincare growth (CC)                          | 16.2%            |
| 9M Therapeutic Dermatology growth (CC)           | 64.4%            |
| 9M Nemluvio net sales                            | USD 735m         |
| FY 2026 sales guidance (CC)                      | +22.5% to +23.5% |
| FY 2026 Core EBITDA margin guidance (CC)         | About 26%        |

Sources: 2025 full year, 23 July 2026 first-half release and 22 October 2026 trading update. [S3](https://www.galderma.com/news/galderma-delivers-record-2025-results) [S4](https://www.galderma.com/news/galderma-H12026-performance) [S5](https://www.galderma.com/news/galderma-reports-q3-2026-results-and-raises-full-year-guidance) The latter is a sales update; do not describe the 26% guidance as actual nine-month profitability. Core EBITDA is the company's adjusted performance measure; use its reconciliation when comparing with IFRS operating income.

**Chart takeaway:** Nine-month growth at constant currency was 13.2% in Injectable Aesthetics, 16.2% in Dermatological Skincare and 64.4% in Therapeutic Dermatology.

### What the numbers tell a finance partner

**The growth story.** Therapeutic Dermatology is growing fastest. This changes the product mix (each business’s share of sales) and the profit Galderma can earn from each additional dollar.

**A simple example of mix.** Suppose a business sells €100 of skincare at a 60% gross margin. It earns €60 of gross profit, the amount left after product costs. It then adds €50 of therapy sales at a 40% margin, earning another €20. Total sales rise to €150 and gross profit to €80, but the overall margin falls to 53% (80 ÷ 150). More sales, more gross profit, a smaller profit per euro of sales. These margins are illustrative, not Galderma’s actual product margins.

**What happened at Galderma?** In H1, management identified gross-margin pressure from product mix, Nemluvio’s net pricing and higher royalties. Gross-to-net means deducting rebates, discounts and other adjustments from gross sales. Royalties are payments to a licensing partner. Meanwhile, improvements in operating expenses (e.g. sales and administration), spending timing and a one-off tariff refund (recovered import duties) helped Core EBITDA margin reach 25.6%. Core EBITDA measures adjusted earnings before interest, taxes, depreciation and amortisation. The margin means roughly \$26 of these earnings per \$100 of sales. A refund may not recur, and delayed spending may appear later. [S4](https://www.galderma.com/news/galderma-H12026-performance)

**Why the guidance matters.** In October, Galderma raised its full-year sales-growth forecast to 22.5–23.5% but kept its Core EBITDA margin target at about 26%, both at constant currency (excluding the effect of currency translation). Finance must update assumptions about patient uptake, realised prices, product costs and spending. The goal is to understand how much of the extra growth can become sustainable earnings. [S5](https://www.galderma.com/news/galderma-reports-q3-2026-results-and-raises-full-year-guidance)

**The ZO Skin Health acquisition.** Galderma agreed to acquire ZO at an enterprise value of \$1.5bn (a valuation of the business). It expects to invest in commercial growth after closing, which may temporarily reduce the group’s 2027 Core EBITDA margin. This is margin dilution: the combined company can grow in sales and even profit while earning less profit per dollar of sales. Closing was expected in Q4 2026 or early 2027, subject to conditions. The FY26 guidance excludes the proposed deal. Finance would model acquisition costs, future returns, cash requirements and the timing of integration separately. [S6](https://www.galderma.com/news/galderma-signs-agreement-acquire-zo-skin-health)

**If asked about strategic finance priorities:** “I would forecast the growth drivers of each business and understand how they translate into profitability and cash. For Nemluvio, I would track patient uptake, rebates and royalty costs. For skincare and aesthetics, I would examine sales channels, demand and commercial spending. I would use those drivers to anticipate margin changes and help Finance decide where to invest.”

**Risks to investigate.** What if demand slows, a launch is delayed, rebates increase, costs rise, exchange rates move against us or products are unavailable? For the acquisition, what if integration costs exceed plan or growth takes longer? Test those assumptions with downside scenarios. These are possible risks to assess, not confirmed internal problems.

### The roles of FP&A, controlling and finance business partnering

FP&A (Financial Planning and Analysis) builds budgets, rolling forecasts and scenarios. Controlling helps ensure financial reporting is reliable and investigates deviations from plans. Business partnering translates those insights into commercial and operational decisions. AI can help with forecasting, reconciliations and reporting, but the finance owner remains accountable for the decision.

### Sources and research notes

\[S3\] [Galderma, FY 2025 results, 5 March 2026.](https://www.galderma.com/news/galderma-delivers-record-2025-results)

\[S4\] [Galderma, H1 2026 results, 23 July 2026.](https://www.galderma.com/news/galderma-H12026-performance)

\[S5\] [Galderma, 9M 2026 trading update, 22 October 2026.](https://www.galderma.com/news/galderma-reports-q3-2026-results-and-raises-full-year-guidance)

\[S6\] [Galderma, proposed ZO Skin Health acquisition, 14 October 2026.](https://www.galderma.com/news/galderma-signs-agreement-acquire-zo-skin-health)

\[S11\] [Galderma annual report 2025 and L’Oréal Dermatological Beauty 2025 portfolio; competitor examples are contextual, not share estimates.](https://www.galderma.com/annual-report-2025) [L’Oréal Dermatological Beauty 2025](https://www.loreal-finance.com/en/annual-report-2025/dermatological-beauty/)

## 2. Hiring-manager questions and answers

Use these as illustrative speaking drafts. Adapt them to your own verified experience and never present a hypothetical project or result as your own. Aim for 60–90 seconds for motivation questions and 90–120 seconds for a substantial project story. Start with your answer, then give evidence.

### A. Motivation, trajectory and fit

#### 1. Tell me about yourself.

A sample structure: “I’m a data scientist interested in how forecasting, optimisation and AI can support commercial and operational decisions. My experience includes **[relevant domain and project]**, where I helped **[specific business outcome]**. I want to build deeper finance judgement and contribute to planning, profitability and resource allocation decisions.”

#### 2. Walk me through your CV.

Start with your quantitative or business background, explain the major stages of your career, and connect each transition to the skills needed in the role. For example, a progression from analytical modelling to commercial decision support could demonstrate technical depth and growing business ownership. Use real roles, dates, responsibilities and outcomes.

#### 3. Why this company?

“A global dermatology company brings together healthcare and commercial analytics. I’m attracted by the variety of business models in aesthetics, skincare and therapeutics. The recent results are also interesting from a finance perspective. Sales are growing rapidly, with therapeutics becoming a larger part of the mix, so the company has to understand how that growth translates into margins, cash and investment decisions. I would like to contribute to those questions in a global organisation.”

#### 4. Why a finance development programme?

“I want to understand the decisions my analysis supports more deeply. I already have a strong foundation in forecasting, pricing and financial modelling. The rotations would help me develop the corporate finance judgement that comes from working inside planning, controlling and business partnering. I also like the expectation to deliver a pilot during each rotation. It gives me the opportunity to learn while contributing something measurable and reusable.”

#### 5. Why a rotational programme at your level?

“I have experience in data science, but I am earlier in my development as a corporate finance professional. I see the rotation as a practical way to build breadth across finance while contributing my technical skills from day one. I’m comfortable learning from experienced controllers and business partners. At the same time, I would bring senior-level analytical execution, stakeholder management and mentoring experience.”

**Possible challenge: will you be bored or overqualified?** “I expect the finance decisions, organisational context and pace of delivery to stretch me. My experience would help me solve problems faster and take responsibility for the pilots. Learning the finance processes in depth is precisely why I am interested.”

#### 6. Why move towards finance?

“The work I have found most rewarding already involves financial and commercial decisions. Pricing work can improve profitability, and financing projects involve allocating limited resources and making payments more predictable. Corporate finance would give me a wider framework for assessing those decisions through margin, cash flow, risk and investment returns. I want to combine that with my technical background.”

#### 7. Why are you considering a career move?

“I would like to build structured corporate finance experience within a global business while continuing to work on problems where data science and AI can have a direct impact. I am particularly interested in planning, investment decisions and business partnering.”

Adapt the answer to your own motivation and circumstances.

#### 8. Where do you see yourself in five years?

“I would like to be leading a portfolio of AI and analytical initiatives that improve financial planning and commercial decisions. Over the next few years, I want to develop the finance judgement and business-partnering experience required to take that responsibility. I would like to be someone a business leader trusts to evaluate a problem, recommend an investment and help deliver the result.”

#### 9. What do you hope to achieve in the programme?

“By the end of the programme, I would like to have delivered pilots with clear business owners and measurable results, developed a solid understanding of corporate planning and controlling, and learned how to translate group-level priorities into local execution. I would also want to leave each rotation with something the next team can use or build on.”

#### 10. What can you contribute immediately?

“I can contribute to forecasting, pricing analytics, data reconciliation and analytical automation. I’m used to working with inconsistent multi-source data and explaining uncertainty to senior stakeholders. My first step would be to understand the team’s priorities and identify a recurring decision where a focused improvement would help. I’d agree the baseline and success criteria before building.”

#### 11. What if your initial rotation is Tax or Treasury?

“I would welcome the exposure. I would first understand the relevant processes, obligations and controls from the finance experts. With Treasury, for example, I could contribute to cash visibility, FX exposure analysis or forecast accuracy while learning how those decisions are governed. I would avoid automating a decision until the team had validated the rules.”

#### 12. What would you do in your first 30 days?

“Meet the business owners, understand the finance calendar, reporting definitions and current pain points, and map the data and tools. I would identify one tractable opportunity, agree a metric and owner, and establish a reliable baseline. By the end of the month I would want a defined pilot scope, access to the right data and a delivery plan.”

### B. Project stories and cross-examination

#### 13. Tell me about your strongest commercial analytics project.

**Illustrative project:** A commercial team wants to choose a price that maximises contribution. A demand model has to produce economically plausible responses to candidate prices. Use relative-price features, consider monotonic constraints and test decision-time behaviour under a range of price scenarios. Evaluate both model performance and expected commercial outcomes, and distinguish estimated contribution from realised profit.

**Technical defence:** Suppose a price rises from €100 to €110 while unit cost is €60. If 100 units still sell, contribution rises from €4,000 to €5,000; if sales fall to 75 units, it falls to €3,750. Compare (price − unit variable cost) × predicted demand under each candidate price and respect volume, channel and price constraints. A downward monotonic constraint means predicted demand cannot rise as price rises, holding other inputs fixed. Historical price changes may reflect anticipated demand; prediction alone does not establish causal elasticity. Explain your validation and actual constraints.

#### 14. Tell me about a finance problem with incomplete data.

**Illustrative project:** A payment team estimates settlement amounts before all transaction records arrive. Delayed records can understate eligible payments, so the team estimates completeness from historical reporting lags, quantifies uncertainty and reconciles revised amounts to prior payments.

**Defend it:** Suppose a ledger contains +€120,000 corrections and −€30,000 corrections. The net adjustment is +€90,000, while the total absolute corrections equal €150,000. Explain how missing records were estimated, how earlier settlements were reconciled, and how revisions were approved. Verify whether amounts are scenarios, approved adjustments or actual payments; avoid double counting.

#### 15. Tell me about an AI or automation project.

**Illustrative project:** Different business units maintain inconsistent product catalogues. A matching pipeline combines text similarity and LLM-based semantic matching, proposes candidates and sends uncertain matches for human review. Evaluate the system on a labelled test set and measure the change in review effort.

**Defend it:** Take two catalogues describing the same medicine in different words. A top-one match is correct if the first suggestion is the true product; top-k means it is among the first k suggestions. A false match could link 250mg to 500mg, which is clinically and financially important. Explain confidence thresholds, precision, recall, manual review and denominators. Fewer candidate reviews mean less work; cash savings require a separate cost reduction.

#### 16. Tell me about a forecasting project.

**Illustrative project:** Forecast product demand across many outlets and items. Compare a pooled forecasting approach such as DeepAR with an existing seasonal baseline at the forecast horizon that planners actually use. Segment results by demand pattern and product importance.

**Defend it:** A 10% relative WAPE reduction means a baseline error of 20% would fall to 18%, a change of 2 percentage points. Explain how far ahead you forecast, how historical splits simulated future predictions, how you handled missing demand and stockouts, and how you assessed low-volume products, seasonal patterns, external drivers and uncertainty. Connect the accuracy improvement to an operational decision.

#### 17. Tell me about your work on causal inference.

**Illustrative project:** A business rolls out a new policy in some sites but not others. A difference-in-differences analysis compares the change in outcomes in the treated sites with the change in comparable untreated sites. Explain parallel trends, clustering, sensitivity checks, and limitations of non-random treatment assignment.

**Finance link:** If sales rise 10% after a campaign but comparable stores without it grow 7% from a comparable baseline, the difference in growth is 3 percentage points. With parallel trends and appropriate assumptions this can inform a difference-in-differences estimate. The same logic matters when evaluating an AI pilot or commercial ROI.

#### 18. Describe a time you led across functions.

Use a verified example of leading across teams. For instance, a hypothetical supply-chain financing project could connect procurement, distribution, invoices and payments. Explain how each team owned part of the process, what decision required collaboration, how you resolved conflicting assumptions, and what measurable outcome followed.

**Complete your STAR:** identify one actual cross-team decision, the differing constraints, your concrete action and the outcome. Distinguish an ongoing initiative from a completed benefit.

#### 19. What are you most proud of?

Choose a genuine project where you delivered something meaningful to stakeholders. Describe the original problem, your analytical contribution, the decision or process that changed, and the lesson you took from it. Quantify the result only where evidence supports it.

### C. Behaviour, leadership and self-awareness

#### 20. How do you adapt to unfamiliar teams?

“I first listen to the people who own the process and learn the language they use. I map the decisions, constraints and available evidence, then identify where my skills can help. I’ve worked in research, commercial analytics, healthcare and automotive, so I am comfortable asking questions and building context quickly. I aim to deliver an early useful piece of work and get feedback before expanding.”

#### 21. Describe a difficult stakeholder or disagreement.

Use a real incident involving a disputed assumption or recommendation. Construct the answer using this scaffold:

- Situation: A stakeholder challenged a specific assumption or recommendation. Name their role and concern, without confidential details.

- Task: Explain the decision you needed to make together and the consequence of delay.

- Action: Listen, identify the disputed assumption, show the relevant evidence or alternatives, and involve the decision owner when needed.

- Result: State what actually changed, including any compromise or unresolved issue, and what you learned.

**Suggested opening:** “I try to establish whether the disagreement is about the data, the model, the decision criteria or an operational constraint. That makes it easier to address the real concern.” Then tell your verified incident.

#### 22. Tell me about a failure or mistake.

An honest example is stronger than an invented success. If the initial pricing approach produced implausible responses and you personally contributed to that design, use it: “We initially did not give enough weight to economic behaviour across price scenarios. When we investigated the predictions, we found an issue. I helped redesign the features and constraints and added checks for decision-time behaviour.” Explain your own responsibility and impact. Otherwise, choose a verified mistake, e.g. an analysis that needed rework because a definition was ambiguous. State the real consequence, corrective action and prevention. Do not blame stakeholders.

#### 23. Describe difficult feedback and your response.

Choose one specific real experience. “I received feedback that \[specific issue\]. I asked for examples to understand the gap, acknowledged what I could improve, and changed \[specific action\]. The next time, \[observable result\].” The key is evidence of changed behaviour. A relevant theme is making an analysis easier for nontechnical finance owners to interpret, but only use it as an incident if it happened.

#### 24. How do you manage competing priorities?

“I compare urgency, financial or operational impact, dependencies and the effort required. I check the priorities with the people who own the decisions, agree which deliverables are time-critical and communicate trade-offs early. If two deadlines conflict, I propose a practical scope or sequence. For high-consequence work, I reserve time for validation.”

#### 25. How do you communicate technical results to executives?

“I lead with the decision I recommend and the magnitude of the effect. I show the two or three drivers, the assumptions and what could change the recommendation. Detailed methodology is available for questions. In healthcare financing, for example, explaining how a payment estimate changes under different data-completeness assumptions can be more useful to a leader than presenting every statistical detail.”

#### 26. How do you influence when leaders disagree with analysis?

“I would ask what assumptions or business constraints are driving the disagreement. I would examine whether they have evidence the model has missed, run sensitivity analyses and make the trade-offs visible. If the evidence remains different from the decision, I would record my recommendation and assumptions clearly and support the accountable decision-maker.”

#### 27. How do you measure success?

“I agree with the business owner what outcome should improve, establish a baseline and identify how we will assess it. For forecasting, I track error and bias alongside the operational decision. For automation, I track adoption, quality, review effort and costs. I distinguish capacity released, modelled benefit and realised financial savings.”

#### 28. How do you mentor colleagues?

“When mentoring colleagues, I aim to make the problem and acceptance criteria clear, encourage them to develop their own approach and review the reasoning as well as the output. I provide context for why a check matters. My goal is for them to handle similar problems independently over time.”

Only describe specific routines and outcomes that you can substantiate.

#### 29. What are your strengths?

“I would highlight analytical problem-solving, adaptability and ownership. I’ve applied quantitative methods across industries, worked with technical and nontechnical colleagues, and taken responsibility for ambiguous projects. I try to connect the analysis to an outcome the business cares about.”

#### 30. What is your development area?

“My experience with traditional accounting, the corporate close and enterprise FP&A systems is less extensive than my experience in modelling. I want to develop that deliberately. Early in a rotation I would learn the reporting definitions, calendar and controls directly from finance owners, while contributing technical capability. I also know that building reliable enterprise systems requires good engineering and partnership with IT.”

#### 31. How would you build relationships during a six-month rotation?

“I’d meet the sponsor, controller, operational owners and relevant IT or data colleagues early. I’d set expectations about how we will measure success and hold regular short working sessions. I would ask for feedback before major milestones. By the end of the rotation, someone in the business should know how to operate the pilot and own the next decision.”

#### 32. Tell me about operating under ambiguity.

“In complex analytical projects, the operational rules and data quality can be different from what we expect at the start. I begin by framing the decision and documenting assumptions. I distinguish what is known from what needs validation, then produce an initial result that can be challenged. This lets stakeholders respond to concrete evidence while I continue refining the analysis.”

Follow with a verified example, such as late-arriving transactions.

#### 33. What if a business leader rejects your forecast?

“I would ask which assumptions they think are wrong and whether there is relevant information unavailable to the model. I would compare their proposed adjustment with the model and the historical evidence. I’d record overrides and evaluate them over time. The aim is a credible forecast that combines appropriate judgement with evidence.”

#### 34. Tell me about a project you would do differently.

Use a genuine example. A defensible reflection on pricing is that you would define decision-quality tests earlier, not only forecast errors. If true for your work, explain how the later constraints or tests improved the analysis. Discuss where earlier stakeholder alignment or stronger data definitions might have saved time, using only a genuine incident.

#### 35. Why should we hire you?

“I bring a combination of quantitative depth, commercial analytics and healthcare experience. I have worked on pricing and demand models, financing methodologies and AI-assisted workflows. I’m also comfortable working with senior stakeholders and learning new domains. I would bring those skills to the programme from day one while building the finance and leadership capabilities the role is designed to develop.”

### Evidence checklist

| Project type | Metric to verify | Evidence or question to prepare |
|---|---|---|
| Pricing optimisation | Modelled incremental contribution or profit | Baseline, price and volume constraints, implementation |
| Demand forecasting | WAPE, bias, realised operational impact | Horizon, benchmark, temporal split, uncertainty |
| Payment adjustment | Net and gross adjustments | Scenario versus paid amounts, reconciliation |
| Data harmonisation | Matching precision, recall, review time | Labelled dataset, coverage, error severity |
| Reporting automation | Time released and avoidable cash costs | Before/after scope, quality and actual savings |
| Causal evaluation | Treatment effect and uncertainty | Comparison group, identification assumptions, robustness |
| Mentoring or leadership | Observable change for team or stakeholders | Your contribution, result and feedback |

Choose metrics that match the question, define the denominator and distinguish your individual contribution from the team's.

## 3. Technical and financial question bank

### Forecasting and finance analytics

#### 36. Design an AI-driven P&L planning system.

“I would build the P&L forecast from the business drivers rather than predict EBITDA directly. For a therapy, I would forecast demand and net revenue per treatment, estimate the cost per unit and plan operating expenses using the commercial and staffing plan. These drivers produce a forecast of sales, gross profit and earnings. I would benchmark new models against the existing Finance forecast, show how changes in the assumptions affect profitability, and let Finance review and approve the forecast before it is used for decisions.”

**A worked example:** Suppose a French market sells a fictional dermatology treatment. Finance is preparing next month’s plan and wants to know whether additional commercial spending is affordable. Forecast at the product–market–month level, then add the results across products, markets and months. The numbers below are illustrative, not Galderma’s actual prices or costs.

**1. Forecast the demand.** The current budget assumes 9,000 treatments. A model predicts 10,000 using previous sales, patient starts, reimbursement/access, seasonal patterns and known commercial activities. Start with a simple seasonal or current Finance baseline, then compare pooled ML or a probabilistic model such as DeepAR using rolling backtests. Only use information that would have been available when the forecast was made. The model can also estimate an 80% prediction interval, e.g. 8,000–12,000 treatments; that helps Finance prepare for uncertainty.

**2. Convert the forecast into money.** The gross price is €100 per treatment, but rebates and discounts average €20. Net price is therefore €80. Net sales = 10,000 × €80 = €800k. At €25 product cost per treatment, COGS = €250k, leaving gross profit of €550k. Assume €300k of operating costs before depreciation and amortisation, including salaries, contracts and the planned campaign. Simplified EBITDA = €550k − €300k = €250k (31.25% of sales). If the group forecasts in USD and its planning rate is \$1.10 per euro, base sales and EBITDA convert to \$880k and \$275k.

**3. Turn the forecast into scenarios.** Finance wants to understand what happens if uptake is slower, rebates rise or supply costs increase. Hold planned operating expense at €300k unless management changes it. The table compares the original budget with three conditional forecasts.

| **Driver / result**    | **Budget** | **Downside** | **Base**  | **Upside** |
|------------------------|------------|--------------|-----------|------------|
| Treatments             | 9,000      | 8,000        | 10,000    | 12,000     |
| Net price (€)          | 80         | 75           | 80        | 80         |
| Unit cost (€)          | 25         | 27           | 25        | 25         |
| Net sales (€k)         | 720        | 600          | 800       | 960        |
| COGS (€k)              | 225        | 216          | 250       | 300        |
| Gross profit (€k)      | 495        | 384          | 550       | 660        |
| Operating expense (€k) | 300        | 300          | 300       | 300        |
| **EBITDA proxy (€k)**  | **195**    | **84**       | **250**   | **360**    |
| **EBITDA margin**      | **27.1%**  | **14.0%**    | **31.3%** | **37.5%**  |

**4. Explain the decision.** Compared with the €195k EBITDA budget, the base forecast adds €55k. The extra 1,000 treatments contribute €55 each (€80 net selling price less €25 variable product cost). If an extra campaign costs €40k, it needs at least 40,000/55 = 728 additional treatments above the no-new-campaign baseline to break even, before cannibalisation or other incremental costs. A weak downside leaves only €84k EBITDA; Finance may therefore approve the campaign in stages, depending on verified uptake. A forecast is not proof that a campaign causes the extra demand; assess incremental lift separately.

**5. Build a controlled planning workflow.** ERP (Enterprise Resource Planning) records actual transactions; EPM (Enterprise Performance Management) manages approved budgets and forecasts. Reconcile sales, rebates and cost totals to Finance’s source before modelling. Use known contract prices, rebate rates, supplier costs and staffing plans where available; model uncertain variables such as patient uptake or payer mix. Save each forecast snapshot, backtest by forecasting horizon and compare WAPE and bias with the current process. Test scenarios separately from prediction intervals: a prediction interval expresses statistical uncertainty about demand, while a scenario changes chosen business assumptions such as rebates and costs. The LLM can draft explanations from validated calculations and approved evidence. Finance reviews overrides, signs off the forecast and publishes the approved version in EPM. Run alongside the existing planning process before scale-up and measure forecast quality, time saved and business decisions.

#### 37. How would you forecast revenue across products and markets?

“Model the underlying drivers and aggregate consistently. For treatments I might forecast eligible patients, adoption, administrations and net price. For skincare I would look at channel distribution, sell-through, promotion and inventory. The models should respect differences in launch maturity, data depth and geography. I would compare a seasonal naive baseline, statistical approaches and pooled ML, and reconcile the results to product and group totals.”

Example: 10,000 eligible patients × 20% uptake × 2 treatments × €100 net price gives €400,000 in potential revenue, before further adjustments. Use local currencies and agreed exchange rates. For a launch, estimate uptake using comparable launches and known access conditions, then revise with evidence. Shipments to distributors can rise even when patient or retail demand is unchanged, so track both when possible.

#### 38. When is a statistical model preferable to machine learning?

“If a series has limited data, stable seasonality, a short horizon or a strong need for interpretability, a seasonal naive, ETS or ARIMA model can be a better starting point. ML can add value when there are many related series, nonlinear drivers and useful covariates. I would compare them on the same backtest and consider stability, explainability, cost and maintenance.”

#### 39. What accuracy measures would you use?

“WAPE is easy to explain at an aggregated level, MAE is useful in original units, RMSE penalises large misses and signed bias identifies persistent under- or over-forecasting. I would also assess performance by product, geography and horizon, and check calibration of prediction intervals. The metric must reflect the cost of the decision.”

Example: actual demand is 100 and 200 units; forecasts are 90 and 210. WAPE = (10+10)/(100+200) = 6.7%, while signed bias = (−10+10)/300 = 0%. The model is unbiased in aggregate but still misses both products. In general WAPE = Σ\|A − F\| / Σ\|A\|; signed bias = Σ(F − A) / Σ\|A\|. A zero actual denominator makes WAPE undefined; check low-volume segments separately.

#### 40. How do you establish a trustworthy evaluation?

“Use rolling-origin backtests with the same horizon and information cutoff used in actual planning. Compare each model with the current process and simple benchmarks. Keep a final holdout for model selection validation, and report variability across origins. Use historical snapshots for forward-looking variables so the test cannot see revised actuals.”

For example: train through June, forecast July–September; advance to July, forecast August–October; evaluate each horizon separately. Avoid random train/test splits and feature leakage.

#### 41. How do you quantify forecast value?

“I link errors to decisions. For inventory, under-forecasting may cause shortages and expediting; over-forecasting can create excess stock or expiry. For finance, forecast bias may lead to poor resource commitments. I would estimate these effects with a loss function, then run a shadow or controlled pilot and track realised measures.”

A forecast improvement has value only if it changes a decision. Suppose the old forecast causes a store to order 100 extra units, and the new forecast reduces that excess to 20. At €2 avoidable carrying or expiry cost per excess unit, the estimated saving is €160. If the store keeps the same order policy, that benefit may not materialise. A 20% reduction in WAPE does not imply a 20% reduction in costs.

#### 42. Explain probabilistic and hierarchical forecasting.

“A point forecast might say we will sell 1,000 units next month. A probabilistic forecast might give an 80% prediction interval of 800 to 1,250 units, which helps us plan for uncertainty. I would check how often actual demand falls inside that range and whether it is narrow enough to guide decisions. With hierarchical forecasting, product and market forecasts must also add up to the group plan; I would reconcile them consistently.”

For example, two markets may each have a 90th-percentile forecast of 100 units, but their peaks may happen at different times. Adding the two 90th percentiles is generally not the group's 90th percentile. Combine joint scenarios that preserve relationships across series. Use interval coverage and sharpness, or pinball loss, which penalises the error differently on either side of a target quantile.

#### 43. How do you forecast a product launch with little history?

“Use analogous launches, a patient or customer adoption funnel, distribution availability and explicit assumptions. Build conservative, base and upside trajectories rather than fitting a complex model to a few observations. Update the plan as early leading indicators arrive and use judgement where data are sparse.”

Imagine a new therapy launches in two markets. In one, reimbursement starts immediately; in the other it begins six months later. The same eligible population does not imply the same first-year sales. Ask for access dates, prices, patient starts, treatment frequency, stock availability and comparable launches. Make each assumption visible so Finance can update it.

#### 44. How would you handle shocks or structural breaks?

“Separate one-time events from persistent changes. For example, a shipment pull-forward can raise one month and depress the next. I would identify the mechanism with business owners, include an intervention or change-point feature where supported, and update scenarios. I would monitor forecast residuals and retrain or change the approach when the process changes.” Do not delete inconvenient observations without a reason.

#### 45. How do you evaluate a forecast under asymmetric costs?

“Define the loss from forecasting too high versus too low. If a stockout is much more expensive than excess stock, evaluate decisions using the corresponding cost-weighted loss or quantile. For an illustrative inventory policy, the target quantile can be shortage cost divided by shortage plus overage cost. The correct quantile depends on replenishment lead times, service constraints and actual costs.”

Example: a shortage costs €4 per unit and excess costs €1. In a simple single-period inventory model, order the 4/(4+1) = 80th percentile of demand, rather than the median. If that quantile equals 120 units, the model suggests 120 because shortages are costlier. This is a simplified economic policy; actual lead times and critical stock-service requirements may change it.

#### 46. What is the difference between forecasting and causal inference?

“Forecasting estimates what is likely to happen under patterns observed in the data. Causal analysis asks what would change if we intervened. A model can predict high sales after a promotion without identifying how much the promotion caused. For investment allocation, I would seek experimental or credible quasi-experimental evidence for incremental outcomes.”

Use randomized tests, matched controls or difference-in-differences with assumptions and robustness checks. Avoid treating feature importance as causal evidence.

### AI, automation and enterprise delivery

#### 47. How would you automate monthly variance commentary?

“Suppose the controller builds a monthly report showing sales €2m below budget. I would use SQL or Python to calculate and reconcile the €2m difference, then supply the LLM with the approved results and verified business explanations. It can draft the commentary and cite those sources. A controller checks material claims before publishing. I would measure whether the process is faster without sacrificing accuracy or increasing rework.”

#### 48. How would you prevent hallucinations?

“Separate the arithmetic from the language generation. Use a curated data layer, structured fields, constrained output and approved sources. Validate reported numbers against the inputs, and require every causal explanation to have evidence. If evidence is missing, the output should say so. Human sign-off, logs, permissions and version control remain part of the workflow.”

Retrieval-augmented generation (RAG) gives the model approved reference material when it drafts an answer. For example, it could retrieve a market note about a delayed launch. The model may still confuse the timing or invent a connection, so verify claims against sources, test misleading inputs and apply access controls. Keep sensitive inputs in approved environments.

#### 49. How do you evaluate the quality of an LLM?

“Create a benchmark of historical reporting packs with approved numbers, expected narrative requirements and examples of difficult cases. Measure numerical correctness, material omissions, unsupported claims, source validity and usefulness to reviewers. Measure latency, cost and review time as well. Use a finance reviewer for judgement-heavy examples and treat regression tests as a release gate.”

#### 50. What is a practical AI pilot architecture?

“Use the enterprise data already approved for the process. Build a read-only validated data layer, a service or scheduled job to compute metrics, a controlled model endpoint, and an output that finance users can review in the tool they use. Maintain logs, authentication, versioning and an owner for support. Work with IT and security on deployment.”

Explain your own technical experience accurately. Distinguish conceptual knowledge of enterprise platforms from hands-on development, production deployment and operational ownership.

#### 51. How would you integrate with Oracle EPM and Snowflake?

“I would first find out where Galderma's approved actuals and plan are held. A data warehouse such as Snowflake provides analytical access; Oracle EPM can manage planning, forecast versions and financial consolidation. For example, I could use approved sales and budget extracts to generate a forecast, check that totals match the finance system, then return a reviewed forecast to EPM through an authorised interface. I would test in a nonproduction environment before any writeback.”

Discuss architecture conceptually unless you have specific hands-on experience. Python/SQL are portable; data ownership, controls and interfaces matter more than brand familiarity.

#### 52. How do you handle missing or inconsistent financial data?

“Understand the source and definition before imputing. Check uniqueness, valid periods and currencies, account mapping, missingness patterns and reconciliations with approved totals. For material missing actuals, flag the gap and ask the owner; estimates should be labelled separately. Where a predictive feature is missing, use a justified fallback and evaluate its impact. Keep data lineage and monitoring.”

#### 53. How would you build a Power BI finance dashboard?

“Agree the decision and audience first. I’d use a governed fact table at a defined grain, dimensions for period, product, market, currency and version, and measures for actual, budget, forecast, prior year and variance. Leaders should see the headline, the biggest drivers and drill-downs; controllers should be able to reconcile figures. Test totals, filter context, permissions and refresh.”

Example: one market sells €100 at a 60% margin; another sells €900 at a 20% margin. Group gross profit is €60+€180=€240 on €1,000 sales, so the group margin is 24%, not the simple average of 40%. Calculate the ratio from the underlying totals. Use consistent calendar, currency, product and forecast-version filters.

#### 54. How would you scale an AI pilot globally?

“Prove value and controls locally, then establish whether other markets have the same decision, data and process. Standardise definitions, interfaces, tests and support model, while allowing justified local differences. Roll out in waves, train business owners and track adoption and outcomes. Expansion should be gated by evidence and accountable owners.”

Pilot gates: data readiness, measurable benefit, safety/quality, local process fit, finance acceptance, sustainable cost and ownership.

#### 55. How do you convince Finance to adopt a model?

“Co-design the solution with the users and start with the current process as a benchmark. Make the results explainable and give users a controlled way to challenge or override them. Run it in parallel, audit disagreements and show where the model improves decisions. Adoption requires training and confidence that someone will support the process after launch.”

#### 56. What is your approach to ROI for AI?

“I would begin with a specific cost or decision. If AI releases 500 staff hours at €50 an hour, that is €25,000 of capacity. If salaries remain unchanged, it is not a €25,000 reduction in cash expenses. If we can cancel €40,000 of external work, that is measurable cash saving. I would compare incremental cash benefits with implementation, compute, maintenance and training costs, including ramp-up and uncertainty, then track NPV, payback and realised impact without double-counting.”

#### 57. What are the most important AI governance controls in Finance?

“Suppose an AI assistant prepares the monthly finance report. I would restrict it to approved data, ensure code performs and checks the arithmetic, and require a controller to approve material results before publication. I would record which data, model and prompt version produced each report. That lets us trace an error, resolve it and fall back to the approved process if necessary. Finance retains ownership of the published figures.”

Additional controls: confidentiality, approved provider/data retention settings, role-based access, local privacy/legal review, fallback process and cost monitoring.

#### 58. What if you must deliver a pilot in six months?

“In month one, agree the business outcome, baseline, sponsor and data readiness. Spend months two and three on a working prototype and testing; month four on shadow operation and user feedback; month five on a controlled pilot; month six on measuring results, documenting support and recommending scale or stop. Each stage should have a decision gate.”

### Financial judgement

#### 59. Revenue grows but profitability falls. What do you do?

“I would walk through the P&L as a story. Did we sell more units, change prices, or sell more of lower-margin products? Did costs per unit, rebates or royalties change? Did marketing, R&D or other expenses increase? I would reconcile actuals with budget and prior year, quantify the effect of each driver, and separate temporary spending from persistent deterioration. Then I would recommend actions with downside and upside scenarios.”

#### 60. How would you optimise working capital?

“I would follow the cash through the business: money is spent on inventory, products are sold, customers pay later and suppliers have their own payment terms. I would analyse overdue receivables, avoidable stock and supplier terms to identify where cash is tied up. Then I would forecast collections and payments and estimate cash release, while protecting product availability and supplier relationships.”

#### 61. How do you choose a commercial investment?

“I would ask how much additional business an investment creates. If a campaign brings €1m of new sales but costs €400k in products and variable expenses, its contribution is €600k before campaign spend. If the campaign also displaces existing sales, subtract that lost contribution. I would compare incremental returns, timing and risk across investments, within the budget and capacity constraints, using NPV when costs and benefits span years.”

#### 62. What would you do if you see a concerning anomaly in financial data?

“I’d check whether it is a data or timing issue, compare it with reconciled totals and contact the responsible owner promptly. If it could affect a material decision, communicate the uncertainty immediately and hold back affected outputs until validated. I would document the correction and investigate the root cause.”

#### 63. Does a positive ROI mean an initiative should be approved?

“No. A project could cost €100 today and return €120 in three years. Its simple ROI is positive at 20%, but if the required return is 10% annually, the present value of €120 is only about €90. It destroys about €10 of value at that hurdle. I would also assess risk, timing, available capacity and whether better alternatives exist. Stage funding if the assumptions remain uncertain.”

#### 64. How would you prioritise AI use cases across Finance?

“Rank decisions by measurable value, feasibility, data readiness, risk and scalability. Start with use cases that can establish an agreed baseline and a controlled pilot. Evaluate recurring costs and ownership. I would avoid treating a high-potential idea as a committed benefit before the evidence is available.”

## 4. Corporate finance crash course

### A. Three statements and the P&L

Follow one product through the company. The P&L (income statement) tells us whether selling it generated profit during the year. The balance sheet tells us what the company owns and owes at a particular date, including unsold inventory and unpaid invoices. The cash-flow statement tells us when money actually came in or went out. A profitable sale can create an unpaid invoice and no immediate cash.

| **Illustrative annual P&L (€m)**     | **Amount** | **Interpretation**                    |
|--------------------------------------|------------|---------------------------------------|
| Gross sales                          | 115        | Invoice/list sales before deductions  |
| Rebates, discounts and returns       | \(15\)     | Gross-to-net deductions               |
| Net sales                            | 100        | Revenue recognised after deductions   |
| COGS                                 | \(40\)     | Cost of products sold                 |
| Gross profit                         | 60         | Net sales minus COGS                  |
| Operating expenses before D&A        | \(35\)     | Selling, marketing, R&D, G&A, etc.    |
| EBITDA                               | 25         | Earnings before interest, tax, D&A    |
| Depreciation and amortisation        | \(5\)      | Cost allocation over useful life      |
| EBIT / operating profit (simplified) | 20         | Profit after D&A, before interest/tax |
| Net interest expense                 | \(3\)      | Funding cost                          |
| Tax expense                          | \(4\)      | Illustrative tax                      |
| Net income                           | 13         | Earnings after expenses               |

Read the example from top to bottom. From €115m of gross sales, €15m of deductions leaves €100m of net sales. After €40m in product costs (COGS), €60m remains as gross profit. Marketing, R&D and other operating expenses take €35m, leaving €25m EBITDA, before depreciation, amortisation, interest and tax. Here D&A is shown separately; in a real P&L it may already be included in costs. Core EBITDA uses additional company-defined adjustments. Avoid subtracting D&A twice.

Margins express how much of each €100 of sales remains at each stage: €60 gross profit (60%), €25 EBITDA (25%), €20 operating profit or EBIT (20%), and €13 net income (13%) after interest and tax. If EBITDA margin rises from 25% to 27%, that is +2 percentage points, or +200 basis points, an 8% relative increase.

**Example linking statements:** A €10m credit sale with €4m cost of goods increases revenue by €10m, COGS by €4m and gross profit by €6m. Receivables rise €10m and inventory falls €4m. There is no immediate cash collection. When the customer pays, cash rises and receivables fall; no new revenue is recognised merely because payment arrived.

Balance sheet identity: Assets = Liabilities + Equity. In the credit-sale example, the P&L reports €6m gross profit before other expenses, but €10m is still owed by the customer. Operating cash flow adjusts earnings for those unpaid invoices, stock and other noncash items. Free cash flow often deducts capital expenditure from operating cash flow. EBITDA excludes financing, tax and noncash depreciation; it does not tell us what cash actually arrived.

### B. Actual, budget, forecast and prior year

| **Term**         | **Meaning**                                      | **Typical use**          |
|------------------|--------------------------------------------------|--------------------------|
| Actual           | Booked and validated result                      | What happened?           |
| Budget           | Approved financial target and resource plan      | Did we deliver the plan? |
| Forecast         | Latest estimate of future performance            | What will likely happen? |
| Prior year       | Comparable historical period                     | Are we growing?          |
| Rolling forecast | Forecast updated regularly over a moving horizon | How should we adapt?     |

At the start of the year, Finance approves a budget: the target and resource plan. When January closes, actuals tell us what happened. February's rolling forecast incorporates those results and estimates what will happen next. The prior year shows how much the business changed. Variance = actual minus budget; relative variance = (actual − budget)/budget when the denominator is meaningful. A higher revenue variance is usually favourable; a higher expense is usually unfavourable.

Example: budget sales 100, actual 110 → +10 or +10% favourable. Budget cost 40, actual 48 → +8 cost or −8 impact on profit. Budget gross profit 60, actual 62 → +2, but gross margin falls from 60% to 56.4%; −3.6 percentage points. Higher profit in euros can coincide with lower margin.

### C. Reported versus constant-currency performance

Suppose a European market sells €100m last year and €110m this year. Locally, sales grew 10%. The group reports in USD: at last year's rate of \$1.10 per euro, €100m was \$110m. This year, the weaker euro converts €110m into just \$110m at \$1.00 per euro. Reported USD growth is zero even though the market grew. Convert this year's €110m at the old rate to get \$121m: constant-currency growth is 10% and the translation effect is −\$11m. Follow the company's FX convention.

Repeat the conversion market by market, then add the converted sales to calculate group growth. Do not average national growth rates. FX translation changes how local results appear in the group's reporting currency; a transaction effect can change actual local costs, e.g. importing supplies invoiced in USD.

### D. Price, volume, mix and gross-margin bridge

A bridge explains how you moved from budget sales to actual sales. Imagine management asking three questions in sequence: What if only the total quantity changed? What if the mix of products also changed? What if we finally used actual net prices? Each step changes one thing, so the total reconciles. For product i, revenue R = Σ qᵢpᵢ (units × realised net price). This sequence allocates the price–volume interaction to price.

- Volume: scale planned units to the actual total, preserving planned product proportions and prices. Effect = (Q_actual − Q_budget) × budget weighted-average price.

- Mix: at the actual total quantity, replace the planned proportions with the actual product quantities, still using budget prices. Effect = Σ q_actual,i × p_budget,i − Q_actual × budget weighted-average price.

- Price: keep actual quantities and replace budget prices with actual prices. Effect = Σ q_actual,i × (p_actual,i − p_budget,i).

- Add FX separately after the local-currency bridge, if needed.

Check: the three effects add to actual revenue minus budget revenue. A two-way bridge can group volume and mix, but separating them tells Finance whether sales increased because more units sold or because the basket shifted toward more expensive products. Case 1 walks through this with real arithmetic on fictional data.

To move from revenue to gross profit, ask what those units cost. GP = Σ qᵢ(pᵢ − unit costᵢ). More units can raise total COGS even when cost per unit is unchanged; isolate that quantity/mix effect before measuring inflation in unit costs. Other drivers may include royalties, freight or write-offs. A rebate already deducted from net price cannot be subtracted again as a separate cost.

### E. Driver-based and rolling planning

A driver-based forecast builds revenue from how the business actually operates. For a therapy, estimate eligible patients × share who start treatment × treatments per patient × realised net price. Skincare may depend on outlets, retail sell-through and stock changes. Convert local sales into the reporting currency. Product costs follow units and unit cost; staff, contracts and launch investments need their own assumptions. The forecast updates when any driver changes.

Example: Q1 sales €20m; expected units +10%, net price −2% → forecast €20 × 1.10 × 0.98 = €21.56m before mix and FX. At 60% gross margin, GP €12.936m; if operating costs €8m, EBITDA proxy €4.936m. Change price, volume, cost and spending assumptions together in coherent scenarios. A budget is an approved target; each rolling forecast reflects information available now. Keep both versions.

### F. Contribution, break-even and operating leverage

If selling one additional unit generates €100 and incurs €40 of variable cost, it contributes €60 toward paying fixed costs and ultimately profit. Contribution is the money left after incremental variable costs; total contribution minus fixed costs gives operating profit in this simplified model. Accounting gross margin may include fixed manufacturing overhead and is useful for reporting; contribution is usually more suitable for a decision about additional units.

Suppose Marketing asks for €300k. With €60 contribution per additional unit, it needs 300,000/60 = 5,000 new units just to recover the campaign cost. If 1,000 existing sales are displaced and each would have contributed €40, the campaign must also recover €40k of lost profit. Break-even becomes €340k/€60 = 5,667 units (rounded up). This is why cannibalisation matters.

Operating leverage: imagine a business already paying €450k in fixed costs, such as contracted capacity. At 10,000 units with €60 contribution each, profit is €600k−€450k = €150k. Sell 1,000 more and the same fixed costs apply, so profit rises to €210k: a 40% profit increase from 10% more volume. The operating leverage ratio is contribution/profit = 4 at the starting point. If sales fall, the fixed costs also magnify losses. Near zero profit the ratio becomes unstable.

### G. Working capital and the cash conversion cycle

Think of the journey of a medicine: Galderma purchases or manufactures it, holds it in stock, sells it to a customer and waits for payment. Inventory is cash invested in unsold goods; receivables are the customer's unpaid bills; payables are sums still owed to suppliers. Operating net working capital = receivables + inventory − payables (simplified). The cash conversion cycle (CCC) estimates how long cash is tied up: days in stock + days waiting for customers − days before paying suppliers.

| **KPI** | **Formula (annual basis)**                         | **What it means**                       |
|---------|----------------------------------------------------|-----------------------------------------|
| DSO     | Average trade receivables / net credit sales × 365 | Days to collect from customers          |
| DIO     | Average inventory / COGS × 365                     | Days inventory is held                  |
| DPO     | Average trade payables / credit purchases × 365    | Days to pay suppliers                   |
| CCC     | DSO + DIO − DPO                                    | Cash tied up across the operating cycle |

Use credit purchases for DPO if available, COGS as a clearly labelled approximation. Use average balances, comparable periods and relevant flows; for monthly calculations use actual period days. A negative cash conversion cycle can be valid depending on the business.

Example: sales €100m, COGS €50m, receivables €15m, inventory €10m, payables €8m. DSO = 54.75 days to collect on average; DIO = 73 days in stock; DPO ≈58.4 days before paying. CCC = 54.75+73−58.4 = 69.35 days. Collect five days sooner and approximately €100m × 5/365 = €1.37m becomes available sooner (assuming stable sales). You have released cash already tied up in invoices; revenue does not increase by €1.37m every year.

A 13-week cash forecast is like a bank-account calendar for the business. Begin with the cash balance, then add expected customer payments and subtract supplier payments, payroll, tax, capex and financing payments each week. A customer whose invoice is disputed may pay later than the due date. Forecast collections from actual payment patterns; ending cash = opening cash + inflows − outflows.

### H. CAPEX, OPEX and investment appraisal

Suppose the company pays €100k for equipment that qualifies as a capital asset with a five-year life. Cash falls by €100k when paid, while the P&L could recognise €20k depreciation annually if straight-line and no residual value. That is CAPEX. Rent, ongoing cloud fees or routine maintenance are ordinarily OPEX, recognised as expenses under applicable rules. Software development is not automatically capitalisable; confirm with Accounting.

| **Measure**  | **Formula**                                                          | **Interpretation**                                                       |
|--------------|----------------------------------------------------------------------|--------------------------------------------------------------------------|
| ROI (simple) | (Total incremental benefits − total incremental costs) / total costs | Undiscounted return relative to cost                                     |
| NPV          | −I₀ + Σ CFₜ/(1+r)ᵗ                                                   | Value today of incremental cash flows                                    |
| IRR          | Rate r that makes NPV = 0                                            | Compare with hurdle rate; may be ambiguous for unconventional cash flows |
| Payback      | Time until cumulative undiscounted net cash flow ≥ 0                 | Speed of cash recovery                                                   |

Why discount cash? At a 10% required return, €100 today could become €110 in one year. So €110 next year is worth €100 today. Now invest €100k and expect €45k of net cash in each of the next three years. ROI compares total undiscounted benefit and cost: (135−100)/100=35%. Payback is 2.22 years assuming even third-year receipts. NPV = −100 +45/1.10 +45/1.10² +45/1.10³ = €11.91k. IRR is the return rate at which NPV becomes zero (about 16.6%). If third-year cash falls to €20k, NPV becomes about −€6.88k. That tells you why the investment hinges on future assumptions.

Use incremental cash flows: what changes because we approve the project? Include implementation, ongoing costs, ramp-up, working capital, tax and residual value where provided. If money was already spent and cannot be recovered, it is a sunk cost and does not change the go-forward decision. If you count capex as an initial cash outflow, do not also count depreciation as cash spending. Consider the alternative use of the budget.

### I. Excel skills for the assessment

| **Task**              | **Practical Excel approach**                                                                |
|-----------------------|---------------------------------------------------------------------------------------------|
| Check source          | Convert range to table; inspect duplicate keys, dates, blanks, units; totals against source |
| Summarise             | PivotTable by category, market and month; SUMIFS for account and period                     |
| Lookup dimensions     | XLOOKUP or INDEX/MATCH; validate unmatched keys                                             |
| Variances             | Actual − Budget; IFERROR(Actual/Budget−1,"N/A") with zero-budget checks                     |
| Weighted margin       | SUM(GrossProfit)/SUM(NetSales), not AVERAGE(row margins)                                    |
| Price/mix bridge      | SUMPRODUCT quantities × prices; separate columns for each counterfactual                    |
| Forecast              | Seasonal naive; moving average; driver cells with explicit assumptions                      |
| Discounted cash flows | =NPV(rate,year1:yearN)+year0; =IRR(year0:yearN)                                             |
| Sensitivity           | Dedicated assumption cells; scenarios or Data Table if available                            |
| Present               | Sort largest drivers; waterfall/bar/line chart; clear units and labels                      |

Maintain a source tab, calculations tab and summary tab if time permits. Avoid hard-coded constants in the middle of formulas; put them in an assumption cell. Include a check such as actual revenue minus (budget revenue + bridge effects); it should be zero within rounding. If Python is available, use it for repeatable calculations; deliver a result the panel can inspect. Excel is sufficient for all six cases here.

### J. Finance mistakes to avoid

- Calling revenue booked today cash collected today.

- Mixing gross invoice sales with net revenue; percentage points with percentage growth.

- Averaging percentages across markets; ignoring denominator and FX.

- Treating gross profit or EBITDA as cash flow or contribution.

- Double-counting price-volume interactions, royalties or inventory release.

- Counting one-time cash release as annual profit; capacity as headcount savings.

- Using correlation or forecast accuracy as evidence of incremental impact.

- Recommending a blanket expense cut without considering growth, service, commitments and timing.

- Building a model before reconciling the data or establishing who owns the decision.

## 5. Business case playbook and six worked cases

### How to handle the actual assessment

A reusable case may be a general business problem that tests numerical reasoning, commercial judgement, prioritisation and presentation, rather than a programming exercise. Expect ambiguity. First ask what decision is requested, time available, presentation duration, audience, whether the data are actual/budget and their units, whether tools and internet are permitted, and whether assumptions may be made. Follow the interview instructions.

| **If given 40 minutes to prepare** | **Your output**                                                                |
|------------------------------------|--------------------------------------------------------------------------------|
| 0–4 min                            | Restate the decision, identify the tables, units and relevant period           |
| 4–10 min                           | Reconcile totals and establish the baseline; flag missing or unreliable inputs |
| 10–22 min                          | Quantify the largest drivers and compare practical options                     |
| 22–28 min                          | Run base, downside and upside (one or two critical assumptions)                |
| 28–36 min                          | Prepare a concise five-slide deck or one-page executive summary                |
| 36–40 min                          | Validate totals, rehearse the opening and decide what to put in appendix       |

Scale the time proportionally if you have 20 or 60 minutes. If the data arrive as a short written case, structure your assumptions and calculations in the same sequence.

**Presentation skeleton (approximately five slides):**

1\. Executive decision: recommendation, estimated impact, confidence and ask.

2\. Diagnosis: two or three key drivers; clear arithmetic and a chart.

3\. Options and sensitivities: why the selected alternative wins, when it fails.

4\. Execution: owners, milestones, data/technology and measures.

5\. Risks and controls: decision gates, unknowns and what you would validate next.

A case panel may challenge how you calculated a result, whether it is causal, and whether your recommendation can be implemented. Say “I assumed X because it was not provided. If it changes to Y, my recommendation changes in this way.” Do not speculate as though you measured something.

**Suggested study priorities:** 1 (P&L) and 3 (AI reporting) are highest yield. Cases 2 (investment), 4 (cash) and 5 (forecast evaluation) are also relevant. Case 6 tests strategic ambiguity and prioritisation. These are practice predictions, not confirmed questions. All case inputs and product labels are fictional.

## Case 1. Growing sales, falling profitability

### Candidate prompt and decision

A regional dermatology business sells three product families. Q3 sales exceeded budget, but the regional CFO says earnings are weak. You have Q3 budget, actual and prior-year data. Explain what happened, quantify each driver, and recommend the next quarter's actions. Suggest an AI-supported planning improvement. Management needs to protect growth without accepting uncontrolled margin deterioration.

**Clarify:** Are these net prices after rebates? Are costs positive expenses? Are volumes thousand units? Is D&A excluded? Are figures in the same currency? Are operating expenses inclusive of launch spend? Assume net sales, common currency, thousands of units and EUR per unit, and operating expenses excluding D&A. No FX detail is supplied.

### Dataset provided

| **Family (fictional)** | **Budget units (000s)** | **Budget price (€)** | **Budget cost/unit (€)** | **Actual units (000s)** | **Actual price (€)** | **Actual cost/unit (€)** |
|------------------------|-------------------------|----------------------|--------------------------|-------------------------|----------------------|--------------------------|
| Injectables A          | 100                     | 100                  | 40                       | 90                      | 98                   | 43                       |
| Skincare B             | 80                      | 50                   | 30                       | 120                     | 48                   | 33                       |
| Therapy C              | 20                      | 200                  | 80                       | 30                      | 190                  | 100                      |

| **Operating expenses (€m)** | **Budget** | **Actual** |
|-----------------------------|------------|------------|
| Sales and marketing         | 2.4        | 2.9        |
| R&D/medical                 | 0.9        | 1.0        |
| G&A and other               | 1.7        | 1.9        |
| Total                       | 5.0        | 5.8        |

Prior-year Q3 net sales €17.0m, COGS €7.8m and operating expenses €4.7m. No further prior-year detail. The EBITDA proxy is GP less opex excluding D&A; this is not Galderma Core EBITDA. The decision is to diagnose Q3 and recommend a plausible path for Q4 with the limited evidence.

### Step 1. Rebuild and check the P&L

Revenue per family = units (thousands) × price / 1,000, producing €m. COGS uses unit cost in the same formula.

| **€m**             | **Budget** | **Actual** | **Impact / variance** |
|--------------------|------------|------------|-----------------------|
| A revenue          | 10.00      | 8.82       | −1.18                 |
| B revenue          | 4.00       | 5.76       | +1.76                 |
| C revenue          | 4.00       | 5.70       | +1.70                 |
| Total sales        | 18.00      | 20.28      | +2.28 (+12.7%)        |
| COGS               | 8.00       | 10.83      | +2.83 unfavourable    |
| Gross profit       | 10.00      | 9.45       | −0.55                 |
| Gross margin       | 55.56%     | 46.60%     | −8.96 pp              |
| Operating expenses | 5.00       | 5.80       | +0.80 unfavourable    |
| EBITDA proxy       | 5.00       | 3.65       | −1.35 (−27.0%)        |
| EBITDA margin      | 27.78%     | 18.00%     | −9.78 pp              |

Prior year GP = 17−7.8 = €9.2m; EBITDA proxy = €4.5m; margin = 26.47%. Actual sales are up 19.3% year on year while EBITDA is down 18.9%. This is a profitability problem even relative to prior year.

Actual GP per family: A = 90×(98−43)/1,000 = €4.95m; B = €1.80m; C = €2.70m. Budget GP = €6.0m, €1.6m and €2.4m respectively. A lost €1.05m GP, partly offset by B and C gains. Revenue growth in lower-margin B and a rise in C cost dilute margin.

### Step 2. Reconcile the price-volume-mix bridge

Follow the CFO's question: why did net sales rise from €18m to €20.28m? Budget was 200k units at an average €18m/200k = €90. Actual was 240k units. To isolate each driver, first keep the budget mix and prices, then use the actual product mix, then use actual prices. Revenue at actual quantities and budget prices = (90×100 +120×50 +30×200)/1,000 = €21m.

- Volume: if the extra 40k units had the same mix and prices as budget, revenue would rise by (240−200)×90/1,000 = €3.60m, to €21.60m.

- Mix: the actual basket would generate €21.00m at planned prices, less than €21.60m. The product proportions changed, so mix effect = 21.00−21.60 = −€0.60m.

- Price: using the actual quantities and prices instead of planned prices gives 90×(98−100)/1,000 +120×(48−50)/1,000 +30×(190−200)/1,000 = −€0.72m.

- Check: 18 + 3.60 − 0.60 − 0.72 = €20.28m.

The volume uplift is substantial, but the sales mix and lower realised prices reduce its conversion to profit. No evidence allows a separate currency estimate.

### Step 3. Bridge to earnings

Now ask what the additional units cost. At actual quantities but the old budget unit costs, COGS would be (90×40 +120×30 +30×80)/1,000 = €9.60m, €1.60m more than budget even without cost inflation. Actual COGS is €10.83m, leaving a further €1.23m from higher unit costs (A €0.27m, B €0.36m, C €0.60m). Operating expenses exceeded budget by €0.80m.

| **EBITDA bridge (€m)**    | **Effect** |
|---------------------------|------------|
| Budget EBITDA proxy       | 5.00       |
| Sales volume              | +3.60      |
| Sales mix                 | −0.60      |
| Net price                 | −0.72      |
| COGS from volume and mix  | −1.60      |
| Higher unit costs         | −1.23      |
| Higher operating expenses | −0.80      |
| Actual EBITDA proxy       | 3.65       |

**Bridge takeaway:** Start at €5.00m. Add €3.60m for volume, then subtract €0.60m mix, €0.72m net price, €1.60m volume/mix costs, €1.23m unit costs and €0.80m opex. The result is €3.65m.

The business would have gained €1.40m gross profit from volume and mix (+3.60−0.60−1.60) if prices and unit costs had stayed constant. Lower prices and higher unit costs took away €1.95m; extra operating expenses took another €0.80m. Result: EBITDA falls by €1.35m. Start with C's largest unit-cost increase and A's declining demand. B added positive gross profit; cutting it simply because its margin is low could harm total profit.

### Step 4. Q4 scenarios and recommendations

A run rate uses the latest actual performance as a starting point for the future. We have no seasonality or launch assumptions, so use Q3's €3.65m EBITDA as the Q4 reference. Ask: what if we recover some net price, reduce product costs and remove avoidable spending? Hold volume and mix constant for this sensitivity, account for any one-time implementation costs and validate price elasticity before acting.

| **€m**        | **Downside** | **Base: targeted recovery** | **Upside** |
|---------------|--------------|-----------------------------|------------|
| Sales         | 20.08        | 20.58                       | 20.88      |
| COGS          | 11.13        | 10.43                       | 10.13      |
| Opex          | 5.90         | 5.60                        | 5.50       |
| EBITDA proxy  | 3.05         | 4.55                        | 5.25       |
| EBITDA margin | 15.2%        | 22.1%                       | 25.1%      |
| Change vs Q3  | −0.60        | +0.90                       | +1.60      |

These are conditional run rates, not guaranteed results. The base case recovers €0.90m (= €0.30m price recovery + €0.40m cost + €0.20m opex). It still misses the €5m Q3 budget reference; the upside closes it. If base price recovery is zero, EBITDA becomes €4.25m before any volume response.

**Priority 1:** Finance and Supply Chain validate C's +€0.60m unit-cost effect and identify feasible procurement, royalty or operational actions. Protect availability and contractual obligations.

**Priority 2:** Commercial teams investigate A demand and realised net price, including rebates and channel mix. Test targeted price or promotion changes with guardrails. Estimate elasticity and monitor unit contribution.

**Priority 3:** Controlling reviews +€0.80m opex for timing, committed launch investment and genuinely avoidable spend. Retain high-value investment; defer low-return spend where feasible.

**AI pilot:** A market-product-month driver forecasting layer with approved price, volume, gross-to-net, unit cost and opex assumptions. Compare against the existing forecast with rolling backtesting and reconciled aggregation. Produce deterministic variance explanations and optional grounded narrative commentary.

### Step 5. Delivery, success and risks

Week 1–2: reconcile COGS/rebate detail; obtain actual vs planned expenses and data vintage. Week 3–4: finance and commercial owners approve actions and scenario assumptions. Months 2–3: test pricing and cost actions, run a shadow forecast. Months 4–6: validate realised impact and scale the pilot if stable.

KPIs: GP and EBITDA margin, unit contribution, A volume, net price, C unit cost, opex vs plan, forecast bias/WAPE, availability, adoption and reconciliation accuracy. Set thresholds with Finance.

Risks: price elasticity may offset price recovery; changing mix may distort unit cost; cost increases may be contractual; spending cuts may harm launches; forecast improvements may not change decisions. Use scenario ranges, commercial approval, documented exceptions and no unapproved changes.

### Presentation and defence

**Executive summary (say this first):** “Q3 sales were 12.7% above budget, but EBITDA was €1.35m below it. The main issue is conversion of volume into margin: net price and unit cost removed €1.95m of gross profit, with another €0.8m of operating spend. I recommend validating C unit costs and A pricing first, alongside a targeted expense review. Conditional base-case recovery is €0.9m. I would protect demand and availability and test those assumptions before committing the forecast.”

Slide 1: decision and headline metrics. Slide 2: P&L table and bridge. Slide 3: product diagnosis. Slide 4: scenario table plus ranked interventions. Slide 5: owners, controls, KPIs and approval request.

**Likely challenges and model answers**

Q: “Why not cut B, the lowest-margin product?” A: Its additional volumes still generated positive incremental contribution under the observed unit costs. We need opportunity cost, capacity and cannibalisation before recommending cuts.

Q: “Do you know why C costs increased?” A: No. The data quantify the unit-cost effect; the mechanism needs cost-component detail and owner validation.

Q: “Why assume Q4 equals Q3?” A: It is a transparent starting run rate, not a seasonal forecast. I would request history, order book and launch calendars. The scenario explicitly varies key drivers.

Q: “What if price cuts drove the growth?” A: Test a price-volume counterfactual using credible elasticity or experimental evidence. If restoring price reduces contribution, choose a different action.

Q: “Could AI solve this?” A: It can improve the speed and consistency of forecasts and variance diagnosis. It cannot reverse royalties or costs by itself. Owners must act.

## Case 2. Allocate commercial investment

### Candidate prompt

The commercial leadership team has €1.0m of additional promotional and market-development budget. Three product-market proposals compete for funding. Management wants the highest incremental profit over the next year while protecting medical and commercial standards. Each option is indivisible, can be undertaken once, and is assumed independent except for the specified cannibalisation. No other capacity constraints are given.

**Clarify:** Is the uplift incremental or total sales? Are margins incremental? Can initiatives be split? Do they cannibalise products or each other? Are spend and benefit in the same period? Assume incremental 12-month net sales before displacement, avoidable contribution margins, and immediate one-year spend. No taxes, capex or timing discount in this simple comparison.

| **Option**                    | **Spend €m** | **Incremental net sales €m** | **Contribution margin** | **Displaced sales €m** | **Displaced margin** |
|-------------------------------|--------------|------------------------------|-------------------------|------------------------|----------------------|
| A: Aesthetics education       | 0.50         | 2.00                         | 50%                     | 0.30                   | 40%                  |
| B: Skincare channel expansion | 0.50         | 1.60                         | 65%                     | 0.20                   | 50%                  |
| C: Therapy access initiative  | 0.60         | 2.40                         | 45%                     | 0.20                   | 40%                  |

### Method and calculations

A campaign may sell more of one product while taking sales away from another. For A, €2m of incremental sales × 50% contribution margin generates €1m. But displaced sales of €0.30m × 40% margin cost €0.12m in lost contribution. Subtract the €0.50m campaign spend and A adds €0.38m. Formula: new sales × new margin − displaced sales × displaced margin − investment. Net incremental sales = new sales − displaced sales; simple ROI = incremental profit/spend. These are modelled contribution estimates, not realised cash.

| **€m unless shown**   | **A** | **B** | **C** |
|-----------------------|-------|-------|-------|
| New contribution      | 1.00  | 1.04  | 1.08  |
| Lost contribution     | 0.12  | 0.10  | 0.08  |
| Spend                 | 0.50  | 0.50  | 0.60  |
| Incremental profit    | 0.38  | 0.44  | 0.40  |
| ROI                   | 76%   | 88%   | 66.7% |
| Net incremental sales | 1.70  | 1.40  | 2.20  |

Enumerate feasible portfolios: none, A, B, C, A+B. A+C and B+C cost €1.10m, exceeding the budget. A+B returns €0.82m incremental profit on €1.0m spending and €3.10m net incremental sales. Select A+B under the supplied assumptions. B has the best standalone ROI, but choosing the highest ratio alone can fail in other constrained allocation problems. Use integer programming for many indivisible projects with multiple constraints.

### Sensitivity and economics

What if our demand uplift estimate is optimistic? Reduce only estimated new sales: 70% uplift realisation means the new sales produce 70% of the expected contribution. Keep spend and displaced contribution fixed as a conservative assumption. For A+B expected new contribution is €2.04m before cannibalisation and spend.

| **Scenario** | **Uplift multiplier** | **A+B profit (€m)** | **C alone profit (€m)** |
|--------------|-----------------------|---------------------|-------------------------|
| Downside     | 70%                   | 0.208               | 0.076                   |
| Base         | 100%                  | 0.820               | 0.400                   |
| Upside       | 120%                  | 1.228               | 0.616                   |

A+B must first recover €1m spend plus €0.22m displaced contribution, or €1.22m. It breaks even at 1.22/2.04 = 59.8% of expected uplift. C needs 0.68/1.08 = 63.0%. If campaigns A and B compete for the same customers, subtract the extra lost profit. The €0.82m base profit of A+B exceeds C's €0.40m by €0.42m; additional interaction losses above that reverse the ranking, all else equal.

**Comparison takeaway:** A+B yields €0.82m under the base assumptions, compared with €0.40m for C alone.

### Analytical approach and implementation

To estimate incremental uplift, consider two comparable groups of stores. One receives the campaign; the other does not. If both grow due to seasonality, only the extra growth in the campaign group may be attributable to the campaign. Randomise eligible stores where feasible, or match groups on pre-trends and use difference-in-differences with assumptions and sensitivity checks. Track spillover, distribution, supply and other campaigns. For a longer-term access investment, compare discounted cash flows, not only one-year profit.

Recommend A+B conditional on validated evidence, and consider staged commitments if the options can be negotiated into a pilot. In weeks 1–2 validate assumptions, legal/medical approvals, capacity and channel baseline. Weeks 3–8: monitor early uptake and adherence to commercial policy; at month 3 assess leading indicators and reallocate uncommitted spend only if permitted. Over 12 months track incremental contribution versus comparison, net sales, retention/repeat purchase, availability, cannibalisation and budget. Do not optimise prescription promotion outside approved rules.

**Risks:** uplift estimates may be correlations; margins may omit incremental fulfilment costs; channel loading may inflate shipments; campaigns may interact; therapy may have strategic longer-term value. Mitigate with causal design, net price and sell-through measures, capacity checks and longer-horizon appraisal.

### Presentation and defence

**Executive summary:** “I would fund A and B under the stated constraints. Together they produce a modelled €0.82m incremental contribution after spending, versus €0.40m for C, with a positive €0.208m downside case. I would validate whether the sales uplift is incremental and whether capacity and medical constraints permit both options. If C has strategic benefits beyond one year, I would request a longer-term cash-flow assessment.”

Slides: decision; option economics; feasible portfolio and downside; experiment and implementation; risks and monitoring.

Q: “Why not C, which has highest gross incremental sales?” A: Profit after spend, displacement and margin is lower, and C prevents funding A or B with the remaining budget.

Q: “Is this a marketing ROI model?” A: It is an incremental contribution business case. The uplift estimates must be validated against a credible counterfactual.

Q: “What if C is important for market access?” A: Assess longer-term benefits, milestones, regulatory and medical requirements, and NPV. The one-year metric may miss strategic value.

Q: “Could you just rank by ROI?” A: Not always. The objective is portfolio profit subject to constraints; individual ratios can lead to suboptimal combinations.

Q: “What if volume is capacity constrained?” A: Recompute feasible quantities and compare contribution per scarce unit of capacity.

## Case 3. Automate finance narrative reporting with AI

### Candidate prompt and dataset

Group Finance prepares a monthly reporting pack across markets. Controllers consolidate data, reconcile variances, request explanations and write commentary. The CFO wants an AI pilot to shorten cycle time and reduce avoidable external support spending, while preserving financial accuracy. Decide whether to fund a full rollout or a smaller proof of value.

| **Input (fictional)**                                                             | **Value**                        |
|-----------------------------------------------------------------------------------|----------------------------------|
| Finance analysts in scope                                                         | 40                               |
| Current report effort per person per month                                        | 10 hours                         |
| Loaded hourly cost of internal analysts                                           | €50                              |
| Target time reduction for adopted workflow                                        | 60%                              |
| Adoption at maturity                                                              | 80%                              |
| Separate annual external support spend demonstrably avoidable if project succeeds | €105k                            |
| Initial implementation at time 0                                                  | €90k                             |
| Annual run and support cost (from year 1)                                         | €45k                             |
| Benefit ramp in year 1                                                            | 50% of steady-state cash benefit |
| Evaluation horizon / discount rate                                                | 4 years / 10%                    |

**Clarify:** Is external spend contractual and avoidable? Is it distinct from internal analyst effort? What is the cost baseline, approval process and security environment? How long is the close? Which actuals are approved? Is there enough historical commentary and evidence? Assume no taxes, residual value, extra working capital or additional capex. Internal salaries are fixed; no headcount reduction. The €105k is a conditional cash-saving estimate, separate from internal time.

### Process and proposed solution

Think of a controller on reporting day. They spend time collecting files, checking account totals, asking why results changed and writing the explanation. AI may help particularly with drafting, while SQL/Python can automate reconciliation. Measure how long each step takes before claiming the model can save all of that time; fix inconsistent source data first.

1\. Bring approved actuals, budget, forecasts and exchange rates from ERP/EPM into a controlled read-only dataset. Every number retains its source, period and version.

2\. Use SQL/Python to calculate the difference between actual and plan, and check that figures add up. A materiality threshold tells the assistant which sizeable differences need commentary.

3\. The system retrieves approved business explanations (e.g., market commentary, launch milestones) scoped by access permissions.

4\. Let the LLM write a short explanation based on the calculated numbers and approved evidence. If it cannot establish a cause, state that it remains under investigation.

5\. Automated checks compare every number to approved results, validate sources and flag omissions. A controller reviews, edits and signs off. The existing workflow remains a fallback.

**Output example:** “Net sales are €2.3m above plan. Volume explains €3.6m, with mix and realised price offsetting €1.3m. The source data do not explain the change in unit cost; Finance is reviewing it.” All calculations come from a validated layer; a causal claim requires evidence.

### Capacity value and cash economics

Today, 40 analysts spend 10 hours each month preparing reports: 40×10×12 = 4,800 hours/year. At €50/hour this represents €240k of staff capacity. A 60% time reduction with 80% adoption releases 4,800×0.60×0.80 = 2,304 hours/year, worth €115.2k. If the analysts remain employed, the wage bill is unchanged, but they can spend those hours on business decisions. Measure where the time goes. Do not add this capacity value to the cash case.

The actual cash opportunity comes from reducing avoidable external support spending. At maturity, €105k can be avoided annually, but the AI costs €45k/year to run. Net cash benefit = €60k/year. In year 1 the benefit is only 50% of maturity, while the full run cost begins: 52.5−45 = €7.5k. The €90k initial investment is separate.

| **Net cash flows €k**   | **Year 0** | **Year 1** | **Year 2** | **Year 3** | **Year 4** |
|-------------------------|------------|------------|------------|------------|------------|
| Base case               | −90        | 7.5        | 60         | 60         | 60         |
| Discounted at 10%       | −90        | 6.82       | 49.59      | 45.08      | 40.98      |
| Cumulative undiscounted | −90        | −82.5      | −22.5      | 37.5       | 97.5       |

Follow the cash: spend €90k now, then earn net €7.5k in year 1 and €60k in each of years 2–4. At the end of year 2, €22.5k remains unrecovered, so payback = 2 +22.5/60 = 2.375 years (assuming even year-3 flows). Discounting yields NPV ≈€52.47k. Undiscounted gross cash benefits total €367.5k and costs €270k; ROI = 97.5/270 = 36.1%. A promising estimate warrants a pilot to validate whether contracts can actually be reduced.

### Sensitivity and decision

| **Scenario** | **Annual mature cash benefit** | **Annual run cost** | **4-year NPV (€k, approx.)** |
|--------------|--------------------------------|---------------------|------------------------------|
| Downside     | €60k                           | €45k                | −69.7                        |
| Base         | €105k                          | €45k                | +52.5                        |
| Upside       | €140k                          | €45k                | +147.5                       |
| Cost overrun | €105k                          | €60k                | +4.9                         |

Let B be the annual avoidable cash benefit and C the annual run cost (both in €k). NPV = −90 + (0.5B−C)/1.1 + Σ for t=2..4 (B−C)/1.1ᵗ. At €45k run cost, annual benefits must exceed about €85.7k to have positive NPV. That is the decision threshold: if Procurement confirms only €70k can be saved, the cash case fails at these assumptions. Capacity release may still have strategic value, but evaluate it explicitly.

**Sensitivity takeaway:** Cash NPV ranges from −€69.7k in the downside to +€147.5k in the upside; the base is +€52.5k.

### Pilot and evaluation

Recommend a staged pilot with two markets and two reporting cycles, a proposed initial cap of €25k within the €90k total implementation budget, and a named Group FP&A sponsor. Month 1: map process, validate cost baseline and approval requirements. Months 2–3: build benchmark and prototype on historical reports. Month 4: shadow reporting and controller feedback. Month 5: controlled pilot. Month 6: evidence review; fund remaining scope only if gates are met.

Test number accuracy, completeness of material drivers, unsupported causal assertions, traceability, permission isolation, exception handling, and reviewer usability. Measure baseline and post-pilot time, rework and elapsed days. Compare like-for-like cycles and track adoption. For cash savings, obtain Procurement/Finance confirmation of reduced external commitments and contracts. Record recurring cost.

Illustrative gates: 100% reconciliation of material numeric claims; zero material unsupported statements in the release benchmark; 100% controller sign-off; at least 40% reduction in equivalent report effort during pilot; expected cash benefit above break-even; run costs within approved envelope. Reassess thresholds with Finance before launch. A zero-error test set is not a guarantee of future zero errors; continue monitoring.

**Risks and controls:** material inaccuracies, source gaps, unsafe sharing, prompt injection via untrusted notes, data drift and model/provider changes, weak adoption, benefit leakage. Limit access, treat retrieved content as data, use approved models and retention, version prompts, validate outputs, keep audit logs and review, and revert to the approved manual process if controls fail.

### Presentation and defence

**Executive summary:** “I recommend a scoped pilot before committing €90k to implementation. Under the supplied assumptions, the base-case cash NPV is €52.5k and payback is 2.4 years, with an additional 2,304 internal hours released annually at maturity. The key condition is demonstrably avoidable external spend of at least €85.7k per year. I would test that alongside reconciliation, commentary accuracy and finance adoption.”

Slide 1: decision and financial case. Slide 2: current process and proposed workflow. Slide 3: cash vs capacity, NPV scenarios. Slide 4: 6-month pilot. Slide 5: controls and go/no-go gates.

Q: “Why not let the LLM calculate the numbers as well?” A: Deterministic calculations are reproducible, testable and reconcile to approved sources. The LLM adds value to language and synthesis.

Q: “Is €115k released time a saving?” A: It is capacity value. It becomes cash saving only if an avoidable cost, vacancy or external commitment is actually removed without counting it twice.

Q: “How do you validate the causal explanations?” A: Require evidence linked to each material explanation; finance reviews exceptions. If there is no evidence, report the variance and flag investigation.

Q: “Why not fully automate publication?” A: Material finance reporting requires an accountable approved sign-off and controls. Start with assisted drafting.

Q: “Why fund a pilot if downside NPV is negative?” A: A limited pilot buys evidence about the main uncertain assumptions and allows a stop before committing the remaining budget.

## Case 4. Release working capital without harming supply

### Candidate prompt and dataset

A growing regional dermatology business faces higher working-capital needs. Management asks for a realistic cash release over 12 months without reducing product availability or damaging supplier relationships. Assume annual net credit sales and stable flow; average balances representative of the year. Purchases detail is unavailable, so use COGS for DPO as an approximation.

| **Baseline inputs (fictional)** | **€m** |
|---------------------------------|--------|
| Annual net sales                | 120    |
| Annual COGS                     | 72     |
| Average trade receivables       | 20     |
| Average inventory               | 18     |
| Average trade payables          | 12     |

Additional qualitative facts: a few customers have overdue disputed invoices; some SKUs have long lead times or short shelf life; critical supply contracts have restrictive payment terms. The dataset does not quantify any of these. Clarify whether balances relate to credit flows, current vs average balances, overdue aging, supplier terms and constraints, inventory by SKU, service levels and purchase values.

### Baseline and cash opportunity

Begin with the journey of cash. €20m sits in unpaid customer invoices, €18m in stock and €12m is owed to suppliers. Net working capital = 20+18−12 = €26m. Relative to annual sales/COGS, DSO = 20/120×365 = 60.83 days waiting for payment; DIO = 18/72×365 = 91.25 days of stock; DPO ≈12/72×365 = 60.83 days before paying suppliers. CCC ≈91.25 days: the approximate time cash is tied up across the operating cycle.

Propose conditional target days of DSO 55, DIO 80 and DPO 65 for the base case. These require feasibility validation using customer, SKU and supplier data. Use annual flows to estimate balances at each target.

| **Metric**  | **Baseline**  | **Target**     | **Cash release (€m)** |
|-------------|---------------|----------------|-----------------------|
| Receivables | €20m / 60.83d | €18.082m / 55d | 1.918                 |
| Inventory   | €18m / 91.25d | €15.781m / 80d | 2.219                 |
| Payables    | €12m / 60.83d | €12.822m / 65d | 0.822                 |
| NWC         | €26m          | €21.041m       | 4.959                 |
| CCC         | 91.25d        | 70d            | 21.25 days shorter    |

Turn a target into euros. If customers pay after 55 days, daily sales of €120m/365 imply target receivables of 120×55/365 = €18.082m. For 80 days of stock, target inventory = 72×80/365 = €15.781m. At 65 days to pay, target payables ≈72×65/365 = €12.822m. The released cash is lower receivables plus lower inventory plus higher payables: €1.918m+€2.219m+€0.822m = €4.959m.

**Cash-release takeaway:** Conditional estimated release totals €4.96m: €1.92m from receivables, €2.22m from inventory and €0.82m from payables.

Suppose the company collects €1m of an old invoice today. Cash increases, receivables fall, and the sale was already booked earlier. The collection is not new profit. The €4.96m cash opportunity is similarly a one-time release. If it reduces borrowing at 5% for a full year, estimated interest savings are about €0.248m annually, conditional on financing and timing. Interest belongs below EBITDA.

### Scenario analysis

| **Scenario** | **DSO** | **DIO** | **DPO** | **Cash release €m** |
|--------------|---------|---------|---------|---------------------|
| Conservative | 58      | 87      | 61      | 1.80                |
| Base         | 55      | 80      | 65      | 4.96                |
| Stretch      | 52      | 74      | 68      | 7.72                |

At fixed flows, release = 26 − (120×DSO/365 +72×DIO/365 −72×DPO/365). The scenarios translate different collection, stock and supplier-payment targets into euros. If the business grows, the same number of days may still require more cash: compare balances with a growth-adjusted baseline. Longer supplier payment terms are helpful only if contractual, financially sensible and safe for supply.

### Actions and analytical methodology

1\. Receivables: a large overdue invoice with an unresolved dispute needs a different action from a reliable customer who normally pays next week. Segment by invoice age, value and dispute reason. A collection-time or survival model can estimate when payment may arrive; compare it with simple aging rules and use the result in a weekly cash forecast.

2\. Inventory: a fast-moving critical medicine needs a different buffer from a slow-moving skincare product near expiry. Use demand variability, supplier lead times and shelf life. If lead-time demand is 100 units with a 20-unit safety buffer, reorder at 120; adjust after simulation of service and expiry. Target avoidable excess while protecting availability.

3\. Payables: use contract terms, invoice due dates and early-payment discounts; negotiate extensions where appropriate, protect critical suppliers and never assume delayed payments are free.

4\. Treasury: combine expected receipts and payments into a rolling 13-week calendar. It can reveal that suppliers are due before major customers are likely to pay, even if the monthly P&L is profitable. Reconcile with bank/ERP actuals and investigate large forecast misses.

**Recommended pilot:** begin with receivables and excess inventory, where action may be easier without changing supplier terms. Month 1: reconcile subledgers, baseline days and service. Months 2–3: pilot prioritisation and stock policy in selected markets/categories. Months 4–5: measure cash, fulfillment and expiry; assess payment-term opportunities. Month 6: decide expansion. Set twelve-month conditional cash target of €5m, with interim realised-cash milestones.

KPIs: cash released versus adjusted baseline, DSO and overdue balances, DIO, DPO, CCC, error/bias of cash forecasts, fill rate/service, expiry/write-offs, supplier disputes and payment-term compliance. Guardrails: no material deterioration in critical-product service and no contract violations. Compare against matched or historical trends adjusted for sales growth and timing.

**Risks:** inaccurate inventory, seasonal balances, demand spikes, reimbursement delays, supplier disruption, lower borrowing need not materialising, and double-counted initiatives. Mitigate through segmentation, contractual review, scenario forecasts, reconciliations and business-owner sign-off.

### Presentation and defence

**Executive summary:** “The operating cycle ties up €26m, with inventory at about 91 days. A conditional target of 55 DSO, 80 DIO and 65 DPO could release approximately €5m in cash. I would start with overdue receivables and demonstrably excess inventory, using service and supplier guardrails. I would validate the feasibility at customer and SKU level before locking targets.”

Slides: NWC and CCC baseline; cash bridge by driver; scenarios; operational pilot; guardrails and measures.

Q: “Why not cut inventory by 20% across all SKUs?” A: Demand variability, lead time, shelf life and criticality differ. Some items need more buffer; cut avoidable excess using policy simulations.

Q: “Would €5m improve EBITDA?” A: It is a working-capital release. Recurring operating or financing benefits must be estimated and tracked separately.

Q: “What if sales rise 20%?” A: Target days at higher flows imply larger balances; the release versus a static baseline may shrink or reverse. Compare with a growth-adjusted baseline.

Q: “Why use COGS for DPO?” A: Credit purchases are unavailable. COGS is an approximation and may diverge due to inventory movement; obtain actual purchases.

Q: “What is the value of a cash prediction?” A: It improves timing visibility for funding and actions; measure actual cash misses, avoided emergency borrowing and collection outcomes rather than accuracy alone.

## Case 5. Select an AI forecast for planning

### Candidate prompt and supplied data

A product planning team uses the existing finance forecast. A new pooled ML model has been tested for six months on one product-market. Finance wants to know whether to replace the current plan. Forecasts were produced at the same one-month-ahead horizon using information available at each origin. Values are thousand units. The figures are simplified; assume orders can follow the forecast one-for-one only for the illustrative financial loss calculation.

| **Month** | **Actual** | **Existing plan** | **ML forecast** |
|-----------|------------|-------------------|-----------------|
| Jan       | 100        | 95                | 103             |
| Feb       | 120        | 105               | 115             |
| Mar       | 90         | 110               | 95              |
| Apr       | 110        | 100               | 112             |
| May       | 130        | 115               | 122             |
| Jun       | 150        | 130               | 142             |
| Total     | 700        | 655               | 689             |

Assumed economic loss: €4 per unit under-forecast, €1 per unit over-forecast. Pilot integration and ongoing support cost together would be €100k per year (first-year total for this simplified decision). Clarify forecast vintage, whether the existing plan includes overrides, real stock/ordering constraints, actual cost of losses, data history, coverage and model maintenance.

### Backtest results

| **Metric**                     | **Existing** | **ML** |
|--------------------------------|--------------|--------|
| Sum absolute error (000 units) | 85           | 31     |
| WAPE                           | 12.14%       | 4.43%  |
| MAE (000 units)                | 14.17        | 5.17   |
| RMSE (000 units)               | 15.14        | 5.64   |
| Signed bias                    | −6.43%       | −1.57% |
| Under-forecast units (000)     | 65           | 21     |
| Over-forecast units (000)      | 20           | 10     |

Start with the monthly misses. In January the actual was 100k units, the old forecast 95k and ML 103k. Old error magnitude = 5k, ML = 3k. Add absolute errors across six months and divide by 700k actual units: WAPE = 85/700 vs 31/700; 7.71 percentage points better, a 63.5% relative reduction. Bias = (sum forecast − actual)/700; negative means underprediction. RMSE weights large errors: old = sqrt((25+225+400+100+225+400)/6), ML = sqrt((9+25+25+4+64+64)/6).

**Forecast takeaway:** The model generally tracks actual demand more closely than the existing plan over the six supplied months; the table provides the underlying monthly values.

The new ML forecast outperforms the supplied existing plan on these observations and is less biased. Six observations in one product-market are not enough to infer robust global performance. It is unclear whether forecast deviations translate into shortages or excess; actual orders, safety stock and lead times matter.

### Financial translation and sensitivity

Translate the errors into a possible business cost. If a forecast shortfall caused a shortage costing €4 per unit and excess stock cost €1, the old forecast's six-month loss would be 65k×€4 +20k×€1 = €280k. ML's would be 21k×€4 +10k×€1 = €94k. The difference is €186k. Doubling it gives a rough €372k annual opportunity if the pattern repeats. Actual stocking decisions, buffers and adoption determine how much can be captured; this is a modelled loss reduction, not a measured saving.

| **Scenario** | **Share of modelled loss reduction realised** | **Annual benefit €k** | **Less annual costs €k** | **Net value €k** |
|--------------|-----------------------------------------------|-----------------------|--------------------------|------------------|
| Downside     | 20%                                           | 74.4                  | 100                      | −25.6            |
| Base         | 50%                                           | 186.0                 | 100                      | +86.0            |
| Upside       | 80%                                           | 297.6                 | 100                      | +197.6           |

The €100k annual project cost must be covered by actual improvements in the decisions. Break-even realisation = 100/372 = 26.9% of the modelled opportunity. At 50%, €186k benefit less €100k cost leaves €86k. If shortages and excess both cost just €1/unit, the annualised benefit before adoption falls to 2×(85−31)k = €108k. These numbers show why the cost of a forecast error matters as much as accuracy.

### Model development and evaluation plan

- Data grain: product-market-week/month, forecast vintage and horizon. Reconcile sales, returns, inventory, channel shipments and demand; identify stockouts and intermittent items. Use future promotions and contract/market variables only as known at the forecast origin.

- Benchmarks: current planning forecast, seasonal naive, ETS or ARIMA; try global gradient boosting and probabilistic models (DeepAR or quantile models) where useful. Feature examples: lags, seasonality, price, launch indicators and agreed causal/exogenous information.

- Backtest: multiple rolling origins across two or more years if available, covering launches, seasons and disruptions; test 1/3/6-month horizons. Evaluate overall and key segment bias, WAPE, cost-weighted loss and interval calibration. Avoid leakage; build forecast versions. Compare reliability and runtime.

- Reconcile forecasts across hierarchy with coherent aggregation, and use joint forecast scenarios for aggregate intervals. For a new product, use analogues, known adoption drivers and management assumptions.

- Pilot: shadow existing finance plan, log human overrides and assess whether they add value. Pilot a constrained ordering or planning decision in selected segments. Compare actual service and cost with a credible baseline; maintain fallback. Governance: role-based access, versioning, monitoring/drift, sign-off.

Recommendation: do not replace the global process immediately. Approve a limited pilot conditional on data readiness and model stability. Month 1 baseline and scope; months 2–3 backtests; month 4 shadow forecasts; months 5–6 controlled decision pilot and costs review. KPIs: WAPE, bias by segment/horizon, calibration, adoption and override performance, fill rate, stockouts, expiry, actual financial outcomes and operating cost. Set acceptance thresholds before testing. No deterioration in critical product service; require positive net value under credible realised assumptions.

### Presentation and defence

**Executive summary:** “The ML forecast reduces WAPE from 12.1% to 4.4% on the six months provided, and reduces modelled forecast-error loss by €186k. That is promising but evidence is limited to one product-market. At a 50% realisation assumption and €100k annual cost, the indicative net annual benefit is €86k. I recommend a controlled pilot to verify value and adoption before replacement.”

Slides: decision; chart and metrics; loss assumptions and scenarios; technical evaluation and deployment; success criteria and stop conditions.

Q: “Can Finance claim the €372k annual saving?” A: No. It is an annualised loss proxy. Realised benefit depends on seasonality, forecast-to-decision linkage and constraints.

Q: “Why use WAPE?” A: Scale-normalised and interpretable at aggregate level; complement it with bias, subgroup, horizon and economic loss measures.

Q: “What model would you use?” A: Establish benchmarks, then compare pooled ML or probabilistic models. Pick the simplest approach that delivers robust decision value.

Q: “Why are under-forecasts more costly?” A: The case assumes a €4 vs €1 penalty. Validate against lost contribution, expedite costs, stock buffers and spoilage.

Q: “How would you handle low-volume products?” A: Evaluate separately, use appropriate intermittent-demand methods or pooled models, avoid undefined percentages and assess critical service requirements.

## Case 6. Ambiguous executive request: global Finance AI portfolio

### Candidate prompt and context

The Group CFO asks, “We want AI across Finance. Where should we start?” There is a six-month window, a €200k pilot budget and a limited technical team. Finance leaders submit three opportunities. The expected benefits are provisional, with no robust pilot history. You need to recommend a portfolio and a review process in incomplete information.

| **Candidate (fictional)** | **Buy/build cost** | **Annual mature cash benefit estimate** | **Annual run cost** | **Readiness and risk**                                         |
|---------------------------|--------------------|-----------------------------------------|---------------------|----------------------------------------------------------------|
| A: P&L forecast           | €100k              | €140k                                   | €45k                | Medium; source mappings incomplete; business owner named       |
| B: Commentary assistant   | €80k               | €95k                                    | €30k                | High; approved data exists; controller review required         |
| C: Receivables risk       | €90k               | €110k                                   | €40k                | Medium; customer data fragmented and legal/local review needed |

Assume projects indivisible, costs paid now, annual cash benefits and run costs accrue for three years; first year benefits are 50% of maturity. Discount rate 10%. Benefits are estimated avoidable cost or incremental contribution; no cash release counted as annual benefit. No quantified project interactions, taxes or residual values. Capacity allows at most two. These assumptions are deliberately sparse.

**Ask:** What financial decision is most urgent? Are benefits avoidable cash costs or capacity? How were they estimated? How many engineers and finance users are available? Which controls restrict data? What do existing tools already provide? Are pilot costs inclusive of integration and support? Are opportunities mutually dependent? What outcome would leadership accept as proof?

### Quantify initial options

To compare projects fairly, discount their cash flows over the same three years. For B, €80k is spent now, year 1 net cash is (€95k×50%−€30k) = €17.5k, and years 2–3 each generate €65k. NPV = −80+17.5/1.1+65/1.1²+65/1.1³ ≈€38.5k. General formula: −cost+(0.5×benefit−run cost)/1.1+(benefit−run cost)/1.1²+(benefit−run cost)/1.1³. The benefit PV multiplier is 2.0323 and run cost multiplier 2.4869.

| **€k**                    | **A** | **B** | **C** |
|---------------------------|-------|-------|-------|
| Year 1 net cash           | 25.0  | 17.5  | 15.0  |
| Year 2 and 3 each         | 95.0  | 65.0  | 70.0  |
| Indicative NPV            | 72.6  | 38.5  | 34.1  |
| Break-even mature benefit | 104.3 | 76.1  | 93.2  |

The €200k constraint means we can choose A+B (€180k initial cost; NPV €111.1k), A+C (€190k; €106.7k) or B+C (€170k; €72.5k). A+B looks best if all estimates are equally reliable. But at only 75% of expected cash benefits, with costs unchanged, NPVs become A €1.5k, B −€9.8k, C −€21.8k; A+B ≈−€8.3k. The biggest nominal opportunity can turn negative when assumptions are wrong.

**Portfolio takeaway:** Estimated NPV is highest for A+B (€111.1k), followed by A+C (€106.7k) and B+C (€72.5k).

### Recommend a staged portfolio

Select B as the initial quick evidence pilot because data readiness is better and the controlled workflow can be benchmarked. In parallel undertake a data-readiness and value-validation phase for A before funding its full build. Provisional intent is A+B, with at least €20k remaining from the cap before any authorised reserve use. Keep C in the backlog until customer data and approvals are available; do not present a full funding commitment based on provisional benefits.

A has the highest estimated NPV, but its source data are incomplete. B can be tested against approved reports now. Starting B first while investigating A buys evidence faster and avoids spending the full budget on an uncertain estimate. If A's data gap is resolved quickly and resources permit, run both pilots. If only one can proceed, compare verified value and readiness. Do not invent a probability of success.

### Method, roadmap, gates and governance

Month 1: confirm business sponsor and decision owners, map source systems, validate financial benefit with Finance and process owners, agree cost estimates, security and evaluation. Give B a small first tranche and A a bounded discovery tranche within their cost envelopes.

Months 2–3: historical B benchmark and prototype; A reconciled dataset and forecasts against existing baseline. Month 4: shadow operation, control failure testing and adoption feedback. Month 5: controlled pilots with signed-off outputs. Month 6: steering committee compares evidence, ongoing costs, implementation capacity and upgrade paths; scale, redesign or stop.

B KPIs: reconciliation, material unsupported claims, review time, adoption and verified cost avoidance. A KPIs: forecast bias/error by horizon, decision quality, forecast effort, adoption and validated financial effect. C future KPIs: collections, cash-flow accuracy, DSO and privacy/contract controls. All initiatives require source lineage, human accountability, change management, support owner, documented assumptions and fallback.

Sensitivity: rank projects again if benefit estimates, delays, run cost or capacity change. Test a delayed first year and conservative benefit scenario. Prevent double-counting finance time or common platform costs across initiatives. Consider reusable components (governed data, orchestration and monitoring), but count savings only when evidenced.

### Presentation and defence

**Executive summary:** “On the provisional figures, A+B is the highest-NPV feasible pair at about €111k and €180k initial cost. With a 25% benefit haircut, that portfolio has negative NPV. I recommend starting B's controlled pilot and A's data-readiness work, with stage gates for full funding. It gives leadership early evidence while protecting the budget and producing a credible route to scale.”

Slides: portfolio decision and budget; NPV and feasibility matrix; uncertainty; staged pilot roadmap; steering committee decision gates.

Q: “Why not select A alone because it has highest NPV?” A: B offers a viable second project within budget if capacity is available, and a quicker path to evidence. A still has the greater indicative value.

Q: “What if the CFO wants all three?” A: Total upfront cost is €270k, exceeding the stated cap; capacity also limits two. Seek a revised budget or sequence the backlog after evidence.

Q: “How would you measure success at month six?” A: Demonstrated controlled operation, owner acceptance, benefit evidence and updated cash economics; global rollout is a separate decision.

Q: “Where does the AI model matter?” A: The method follows the business problem. Forecasting needs a tested predictive model, commentary needs grounded generation, collections needs risk and timing models. Shared data controls matter across all.

Q: “What about a positive pilot with no business adoption?” A: Diagnose workflow fit and ownership. Without adoption there is no demonstrated decision benefit. Redesign or stop before scaling.

## 6. Case defence, senior leadership and final rehearsal

### Answer challenge questions without losing the thread

Use four moves: acknowledge the issue; separate fact from assumption; explain the numerical consequence; propose what to validate or do next. A strong answer can acknowledge uncertainty while preserving a decision.

| **Common challenge**                         | **Strong response pattern**                                                                                                                |
|----------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|
| “Why did you assume that?”                   | “It wasn't supplied. I used X as a transparent base. At Y the result is Z, so I'd validate it with the owner.”                             |
| “Are you sure the impact is causal?”         | “This analysis shows an association or scenario. I'd need a credible comparison or experiment to claim incremental impact.”                |
| “What if data are wrong?”                    | “I have reconciled the available totals. I would hold affected decisions, check source definitions and rerun the analysis when corrected.” |
| “Why is this financially important?”         | “It changes this specific decision; we can measure its impact through contribution, cash, cost or risk.”                                   |
| “Why not deploy immediately?”                | “The pilot establishes stability, control and value. I'd scale after evidence and owner acceptance.”                                       |
| “How much money do we actually save?”        | “Here is the confirmed cash benefit, here is the modelled opportunity and here is released capacity. They require different evidence.”     |
| “Which problem would you solve first?”       | “The largest controllable driver with a named owner and near-term action, while protecting material constraints.”                          |
| “What would invalidate your recommendation?” | State a decision threshold: a benefit below break-even, cost above limit, service breach, or key assumption disproved.                     |

### Senior finance leadership interview

A senior finance leadership discussion may assess judgement, ambition and organisational fit. These are illustrative practice questions, not confirmed interview questions.

#### How would you decide which AI initiative to take to the steering committee?

“I would present a short business case: decision, current cost or opportunity, evidence, proposed solution, expected incremental value, risks and ownership. I would make assumptions transparent and separate a pilot request from scale funding. I'd present what success looks like and when we would stop.”

#### What does finance leadership mean to you?

“It means taking responsibility for the quality of decisions and the outcomes they create. That includes understanding the operational context, being clear about financial trade-offs, working with different functions and helping others develop. Technical expertise helps me analyse the problem; finance leadership adds judgement and accountability.”

#### How do you balance innovation with control?

“Start small enough to test the idea while keeping financial controls in place. Use approved data, reconciliations, clear decision rights and measurable acceptance criteria. Give people a way to challenge the results. If a control fails, pause and fix it. I want the pilot to be trustworthy enough for the business to adopt.”

#### How would you handle a project that fails in a rotation?

“I would identify whether the issue is data, economics, method, adoption or process fit. I would communicate it early, adjust scope where evidence supports it, and stop if the business case no longer works. I would document what we learned and what can be reused. A well-managed stop can protect resources and inform future decisions.”

#### What would you do differently from a traditional FP&A analyst?

“I bring statistical modelling, experimentation and automation skills, which can help uncover drivers and test decisions systematically. I would learn from FP&A colleagues about accounting definitions, business dynamics and planning judgement. Together we can create forecasts that are both analytically sound and useful to the business.”

#### What is a major finance opportunity in a growing healthcare company?

“Based on public results, I am interested in planning as the product mix changes and major launches scale. A unified driver-based forecast with clear assumptions for volumes, net prices, costs and investments could help Finance understand risks earlier. I would validate that priority with the teams before choosing a pilot.”

### Questions for your interviewers

Choose two or three you genuinely want answered; do not interrogate them.

- “What would make you say after the first six months that this hire has been successful?”

- “Which finance decisions currently have the greatest gap between available data and the insight the business needs?”

- “How do you decide whether a successful pilot is ready to scale across markets?”

- “How do you balance development in Finance with the expectations of a senior data scientist?”

- “Who owns a solution after the participant moves to the next rotation?”

- “Where do you see the greatest opportunity for AI to improve the quality or speed of Finance decisions over the next two years?”

- “How does the steering committee evaluate the business value and adoption of pilots?”

### Self-assessment rubric for case practice

Score each dimension 0 (weak), 1 (adequate), 2 (strong). A score of at least 14/18 with no zero in financial arithmetic or evidence is a useful practice target, not a Galderma scoring system.

| **Dimension**        | **Strong performance (2 points)**                            |
|----------------------|--------------------------------------------------------------|
| Decision framing     | Clear decision, objective, constraints; clarifying questions |
| Data integrity       | Units, periods, totals, assumptions and missingness checked  |
| Financial arithmetic | Calculations reconcile; margin/cash/ROI treated correctly    |
| Diagnosis            | Identifies and quantifies major drivers                      |
| Recommendation       | Prioritised actions tied to financial and operational impact |
| Sensitivity          | Key uncertainties and break-even or downside assessed        |
| Technical depth      | Method fits data, benchmark, evaluation and controls         |
| Execution            | Owner, timeline, adoption, KPIs and stop/scale criteria      |
| Presentation         | Clear headline, evidence, limits and defensible responses    |

### Last-minute review sheet

**Three stories:** Choose three verified examples in commercial analytics, financial or operational modelling, and AI automation. Know your exact role, data, baseline, result, difficulty and lesson. Forecasting and causal evaluation are useful additional examples.

**Company analysis example (dated disclosures):** \$4.765bn 9M sales; +25.1% nine-month constant-currency growth; ~26% FY Core EBITDA margin guidance. Updated FY sales-growth guidance +22.5% to +23.5% CC. Know Nemluvio, Dysport, Relfydess, Cetaphil, Restylane, Sculptra, Alastin. Know the proposed ZO acquisition and distinguish guidance from actuals.

**Five finance equations:** net sales = gross sales less deductions; gross profit = sales − COGS; EBITDA proxy = GP − opex before D&A; CCC = DSO+DIO−DPO; NPV = discounted incremental future cash flows minus initial spend. For price-volume-mix, reconcile every effect to the change in sales.

**Five AI principles:** start from a decision; establish a baseline; avoid leakage; link accuracy to real decisions and financial outcomes; build validation, owners and adoption into the pilot.

**Your final first sentence in a case:** “I recommend \[action\] because the data show \[driver and estimated financial impact\]. This depends most on \[assumption\], which I would validate through \[next step\].”

**Before the interview:** confirm CV metrics, prepare genuine disagreement/failure/feedback examples, arrive early, take notes on the case instructions, and use the permitted tools. If challenged, slow down, think and show the arithmetic. Demonstrate finance judgement under uncertainty.

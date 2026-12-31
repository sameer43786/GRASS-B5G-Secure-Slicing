# =============================================================================
# RISK-ADAPTIVE SECURE NETWORK SLICING MILP
# By: Sameer Ali | Contact: sameer43786@gmail.com
#
# Revised for reviewer-driven validation:
# - linear anti-spoofing
# - exact risky-grant and collusion flags
# - dynamic external risk scores
# - explicit targeted attack requests
# - SLA shortfall for overload feasibility
# - switchable soft/hard security for baselines and ablations
#
# IMPORTANT:
#   malicious[u] and attack_target[u,s,r] are ground truth for EVALUATION ONLY.
#   They never appear in the objective or operational security constraints.
# =============================================================================

set USERS ordered;
set SLICES ordered;
set RESOURCES ordered;

# ----------------------------- Network/request inputs --------------------------
param demand{USERS,SLICES} integer >= 0;
param request_allowed{USERS,SLICES,RESOURCES} binary default 0;
param capacity{RESOURCES} integer >= 0;
param slice_priority{SLICES} >= 0;
param sla_ratio{SLICES} >= 0, <= 1;

# ----------------------------- Operational risk inputs -------------------------
param risk_score{USERS} >= 0, <= 1;
param risk_flag{USERS} binary;

# ----------------------------- Ground truth, evaluation only -------------------
param malicious{USERS} binary default 0;
param attack_target{USERS,SLICES,RESOURCES} binary default 0;

# ----------------------------- Policy switches/weights -------------------------
param soft_security binary default 1;
param hard_security binary default 1;

param risk_alloc_ratio >= 0, <= 1 default 0.25;
param high_risk_max_slices integer >= 1 default 1;
param pair_risk_cap integer >= 1 default 1;

param lambda_risk >= 0 default 1.0;
param lambda_sla >= 0 default 10.0;
param lambda_conflict >= 0 default 5.0;
param lambda_risky_grant >= 0 default 2.0;

param M_USR := card(SLICES) * card(RESOURCES);
param M_U := card(USERS);

param total_demand{u in USERS} := sum{s in SLICES} demand[u,s];

# Integer high-risk allocation budget.
#
# A fractional limit such as 0.25*demand would unintentionally force
# complete denial whenever demand is small because w is binary.
#
# Therefore:
#   - zero ratio or zero demand -> zero high-risk allocation budget;
#   - positive ratio with a fractional result below one -> permit one unit;
#   - otherwise use floor(risk_alloc_ratio * total_demand).
#
# This remains a policy parameter and must be sensitivity-tested.
param high_risk_alloc_cap{u in USERS} integer >= 0 :=
    if total_demand[u] = 0 or risk_alloc_ratio = 0 then 0
    else if risk_alloc_ratio * total_demand[u] < 1 then 1
    else floor(risk_alloc_ratio * total_demand[u]);

# ----------------------------- Decision variables ------------------------------
var w{USERS,SLICES,RESOURCES} binary;
var user_slice_used{USERS,SLICES} binary;
var user_resource_used{USERS,RESOURCES} binary;

# y[u] = 1 iff operationally high-risk user u actually receives >=1 allocation.
var y{USERS} binary;

# z[s,r] = 1 iff >=2 operationally high-risk users share pair (s,r).
var z{SLICES,RESOURCES} binary;

var p{USERS} integer >= 0;
var q{USERS} integer >= 0;

# Service shortage in resource-unit equivalents.
var sla_shortfall{USERS,SLICES} >= 0;

# ----------------------------- Objective ---------------------------------------
maximize Total_Secure_Utility:
      sum{u in USERS,s in SLICES,r in RESOURCES}
          slice_priority[s] * w[u,s,r]

    - soft_security * lambda_risk *
      sum{u in USERS,s in SLICES,r in RESOURCES}
          risk_score[u] * slice_priority[s] * w[u,s,r]

    - lambda_sla *
      sum{u in USERS,s in SLICES}
          sla_shortfall[u,s]

    - soft_security * lambda_conflict *
      sum{s in SLICES,r in RESOURCES}
          z[s,r]

    - soft_security * lambda_risky_grant *
      sum{u in USERS}
          y[u];

# ----------------------------- Feasibility -------------------------------------

# C1. Allocate only explicitly requested/eligible tuples.
s.t. C1_Request_Eligibility{u in USERS,s in SLICES,r in RESOURCES}:
    w[u,s,r] <= request_allowed[u,s,r];

# C2. Shared physical capacity across all slices.
s.t. C2_Physical_Resource_Capacity{r in RESOURCES}:
    sum{u in USERS,s in SLICES} w[u,s,r] <= capacity[r];

# C3. Per-user per-slice allocation cannot exceed demand.
s.t. C3_Demand_Upper_Bound{u in USERS,s in SLICES}:
    sum{r in RESOURCES} w[u,s,r] <= demand[u,s];

# C4. Minimum service target with measurable slack.
s.t. C4_SLA_Service_Target{u in USERS,s in SLICES}:
    sum{r in RESOURCES} w[u,s,r] + sla_shortfall[u,s]
        >= sla_ratio[s] * demand[u,s];

s.t. C4b_SLA_Shortfall_Bound{u in USERS,s in SLICES}:
    sla_shortfall[u,s] <= demand[u,s];

# ----------------------------- Exact footprint links ---------------------------

s.t. C5a_User_Slice_OR_Upper{u in USERS,s in SLICES}:
    sum{r in RESOURCES} w[u,s,r]
        <= card(RESOURCES) * user_slice_used[u,s];

s.t. C5b_User_Slice_OR_Lower{u in USERS,s in SLICES}:
    user_slice_used[u,s] <= sum{r in RESOURCES} w[u,s,r];

s.t. C6a_User_Resource_OR_Upper{u in USERS,r in RESOURCES}:
    sum{s in SLICES} w[u,s,r]
        <= card(SLICES) * user_resource_used[u,r];

s.t. C6b_User_Resource_OR_Lower{u in USERS,r in RESOURCES}:
    user_resource_used[u,r] <= sum{s in SLICES} w[u,s,r];

s.t. C7_Slice_Footprint{u in USERS}:
    p[u] = sum{s in SLICES} user_slice_used[u,s];

s.t. C8_Resource_Footprint{u in USERS}:
    q[u] = sum{r in RESOURCES} user_resource_used[u,r];

# ----------------------------- Hard security ----------------------------------

# C9. High-risk allocation throttle. Policy is disabled when hard_security=0.
s.t. C9_High_Risk_Allocation_Throttle{u in USERS}:
    sum{s in SLICES,r in RESOURCES} w[u,s,r]
        <= high_risk_alloc_cap[u]
           + M_USR * (1 - hard_security * risk_flag[u]);

# C10. Linear anti-spoofing: high-risk users can span only a configured number
# of slices. This replaces the nonlinear product in the original model.
s.t. C10_Linear_Anti_Spoofing{u in USERS}:
    sum{s in SLICES} user_slice_used[u,s]
        <= high_risk_max_slices
           + card(SLICES) * (1 - hard_security * risk_flag[u]);

# C11. Pair-level collusion containment.
s.t. C11_Pair_Risk_Cap{s in SLICES,r in RESOURCES}:
    sum{u in USERS} risk_flag[u] * w[u,s,r]
        <= pair_risk_cap + M_U * (1 - hard_security);

# ----------------------------- Exact security flags ----------------------------

# C12. Exact y[u].
s.t. C12a_Risky_Grant_Only_For_High_Risk{u in USERS}:
    y[u] <= risk_flag[u];

s.t. C12b_Risky_Grant_Activation{u in USERS}:
    sum{s in SLICES,r in RESOURCES} w[u,s,r]
        <= M_USR * (y[u] + 1 - risk_flag[u]);

s.t. C12c_Risky_Grant_Exactness{u in USERS}:
    y[u] <= sum{s in SLICES,r in RESOURCES} w[u,s,r];

# C13. Exact z[s,r] for any number of high-risk users.
# If z=0, count<=1. If count>=2, z is forced to 1.
s.t. C13a_Conflict_Activation{s in SLICES,r in RESOURCES}:
    sum{u in USERS} risk_flag[u] * w[u,s,r]
        <= 1 + (M_U - 1) * z[s,r];

# z cannot be 1 unless at least two high-risk users truly share the pair.
s.t. C13b_Conflict_Exactness{s in SLICES,r in RESOURCES}:
    2 * z[s,r]
        <= sum{u in USERS} risk_flag[u] * w[u,s,r];

# =============================================================================
# END MODEL
# =============================================================================

# C14. Budget for total simultaneous grants per slice-resource pair (units).
# A budget of card(USERS) leaves the original feasible region unchanged.
param predictive_budget {SLICES,RESOURCES} integer >= 0 default 100;
s.t. C14_Generative_Pair_Containment {s in SLICES,r in RESOURCES}:
    sum {u in USERS} w[u,s,r] <= predictive_budget[s,r];

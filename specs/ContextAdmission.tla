---------------------------- MODULE ContextAdmission ----------------------------
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    Tenants,          \* Finite set of tenant identifiers, e.g. {"lakeshore", "other"}
    Records,          \* Finite set of evidence record identifiers
    MaxBudget,        \* Hard input token budget
    RequestTenant,    \* Tenant issuing the current request
    ValidAt,          \* Date of loss (integer epoch day)
    KnownAt           \* Decision-time timestamp (integer epoch second)

VARIABLES
    recTenant,        \* Function Records -> Tenants \cup {"SHARED"}
    recValidFrom,     \* Function Records -> Int
    recValidTo,       \* Function Records -> Int
    recRecordedAt,    \* Function Records -> Int
    recTokens,        \* Function Records -> Nat
    recMandatory,     \* Function Records -> BOOLEAN
    admitted,         \* Subset of Records admitted to the compiled packet
    stateVersion,     \* Authoritative external state version at compile vs execute
    compiledVersion,  \* State version observed when packet was compiled
    actionStatus      \* "IDLE" | "EXECUTED" | "REFUSED_TOCTOU"

Admissible(r) ==
    /\ (recTenant[r] = RequestTenant \/ recTenant[r] = "SHARED")
    /\ recValidFrom[r] <= ValidAt /\ ValidAt < recValidTo[r]
    /\ recRecordedAt[r] <= KnownAt

Init ==
    /\ recTenant \in [Records -> Tenants \cup {"SHARED"}]
    /\ recValidFrom \in [Records -> {1, 2, 3}]
    /\ recValidTo \in [Records -> {4, 5}]
    /\ recRecordedAt \in [Records -> {1, 2, 3}]
    /\ recTokens \in [Records -> {10, 20}]
    /\ recMandatory \in [Records -> BOOLEAN]
    /\ admitted = {}
    /\ stateVersion = 1
    /\ compiledVersion = 1
    /\ actionStatus = "IDLE"

CompileAdmit ==
    /\ admitted' = { r \in Records : Admissible(r) }
    /\ compiledVersion' = stateVersion
    /\ UNCHANGED <<recTenant, recValidFrom, recValidTo, recRecordedAt, recTokens, recMandatory, stateVersion, actionStatus>>

ConcurrentExternalWrite ==
    /\ stateVersion' = stateVersion + 1
    /\ UNCHANGED <<recTenant, recValidFrom, recValidTo, recRecordedAt, recTokens, recMandatory, admitted, compiledVersion, actionStatus>>

ExecuteAction ==
    /\ actionStatus = "IDLE"
    /\ IF stateVersion = compiledVersion
       THEN /\ actionStatus' = "EXECUTED"
            /\ stateVersion' = stateVersion + 1
       ELSE /\ actionStatus' = "REFUSED_TOCTOU"
            /\ UNCHANGED stateVersion
    /\ UNCHANGED <<recTenant, recValidFrom, recValidTo, recRecordedAt, recTokens, recMandatory, admitted, compiledVersion>>

Next == CompileAdmit \/ ConcurrentExternalWrite \/ ExecuteAction

\* Safety Invariant 1: Tenant Noninterference — zero cross-tenant records ever admitted
InvTenantIsolation ==
    \A r \in admitted : recTenant[r] = RequestTenant \/ recTenant[r] = "SHARED"

\* Safety Invariant 2: Bitemporal Applicability — every admitted record valid & known as-of
InvTemporalValidity ==
    \A r \in admitted :
        /\ recValidFrom[r] <= ValidAt /\ ValidAt < recValidTo[r]
        /\ recRecordedAt[r] <= KnownAt

\* Safety Invariant 3: TOCTOU Action Safety — never executes against a stale compiled state
InvNoStaleActionExecution ==
    (actionStatus = "EXECUTED") => (stateVersion = compiledVersion + 1)

Safety == InvTenantIsolation /\ InvTemporalValidity /\ InvNoStaleActionExecution
=============================================================================

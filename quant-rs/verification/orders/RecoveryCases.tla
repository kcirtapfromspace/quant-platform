-------------------------- MODULE RecoveryCases ---------------------------
EXTENDS PaperOrders, TLC

\* Observe every first-session verification following both outbound requests.
\* An abort is always possible. A transition to ready means reconciliation
\* was permitted. The observer adds no transitions or filtering to Next.
Compare ==
    /\ claim = 1 /\ pc = "checking"
    /\ posts[1,1] = 1 /\ posts[1,2] = 1
    /\ status[1,1] = "submitted" /\ status[1,2] \in {"submitted", "pending"}

Observe ==
    /\ Next
    /\ IF Compare
       THEN PrintT(<<"case", status[1,2], remote[1,1], remote[1,2],
                     observation, BrokerPosition(1), BrokerPosition(2),
                     pc' = "ready">>)
       ELSE TRUE
=============================================================================

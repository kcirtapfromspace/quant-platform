------------------------------ MODULE BatchFunds ------------------------------
EXTENDS Integers

\* One sale and two buys in different symbols. Prices and balances are
\* integer money ticks. One fill transfers one whole inventory tick.
Orders == 1..3
Buys == {2,3}
Initial == <<2,0,0>>
Requested == <<3,2,3>>
Mark == <<20,20,30>>
NameCap == 60
Existing == Initial[1] * Mark[1]
Min(a,b) == IF a < b THEN a ELSE b
Fee(x) == x \div 10
Debit(x) == x + Fee(x)
Credit(x) == x - Fee(x)
Cases == { [cash |-> 120, power |-> 120, gross |-> 140],
           [cash |-> 120, power |-> 100, gross |-> 140],
           [cash |-> 120, power |-> 120, gross |-> 120],
           [cash |->  80, power |-> 120, gross |-> 100] }

VARIABLES account, plan, pending, filled, notional, balance, settled, applied, holdings, savedCash

\* Post-sizing admission. The gross ceiling already reflects the fee buffer.
\* Do not release cash or exposure on the strength of a planned sale.
Available == Min(Min(account.cash, account.power), Debit(account.gross - Existing))
Reserve(i) == Debit(Mark[i])
Admit(i, funds) ==
    LET qty == Min(Requested[i], NameCap \div Mark[i])
    IN IF qty * Reserve(i) <= funds THEN qty ELSE 0
Batch(first) ==
    LET qty == Admit(first, Available)
        left == Available - qty * Reserve(first)
    IN [i \in Orders |-> CASE i = 1 -> Min(Requested[1], Initial[1])
                           [] i = first -> qty
                           [] OTHER -> Admit(i, left)]

Init ==
    /\ account \in Cases
    /\ \E first \in Buys : plan = Batch(first)
    /\ pending = {i \in Orders : plan[i] > 0}
    /\ filled = <<0,0,0>> /\ notional = <<0,0,0>>
    /\ balance = account.cash
    /\ settled = FALSE /\ applied = <<0,0,0>>
    /\ holdings = Initial /\ savedCash = account.cash

\* Fills can arrive in any order. Each buy pays its limit or ten ticks less.
\* Market sale proceeds are credited net of fees only upon execution.
Prices(i) == IF i = 1 THEN {10,20} ELSE {Mark[i]-10, Mark[i]}
Fill(i, p) ==
    /\ filled' = [filled EXCEPT ![i] = @ + 1]
    /\ notional' = [notional EXCEPT ![i] = @ + p]
    /\ balance' = IF i = 1 THEN balance + Credit(p) ELSE balance - Debit(p)
    /\ pending' = IF filled'[i] = plan[i] THEN pending \ {i} ELSE pending
    /\ UNCHANGED <<account, plan, settled, applied, holdings, savedCash>>

\* Rejection before any fill, or cancellation/expiry of a partial remainder.
Stop(i) ==
    /\ pending' = pending \ {i}
    /\ UNCHANGED <<account, plan, filled, notional, balance, settled, applied, holdings, savedCash>>

\* Terminal reconciliation takes authoritative cash and applies only the
\* incremental quantity. Replay of the same report is allowed indefinitely.
Side(i) == IF i = 1 THEN -1 ELSE 1
Settle ==
    /\ pending = {}
    /\ holdings' = [i \in Orders |-> holdings[i] + Side(i) * (filled[i] - applied[i])]
    /\ settled' = TRUE /\ applied' = filled /\ savedCash' = balance
    /\ UNCHANGED <<account, plan, pending, filled, notional, balance>>

Next == Settle \/ (\E i \in pending : Stop(i) \/ (\E p \in Prices(i) : Fill(i,p)))

Committed == plan[2] * Reserve(2) + plan[3] * Reserve(3)
Remaining(i) == IF i \in pending THEN plan[i] - filled[i] ELSE 0
Spent == Debit(notional[2]) + Debit(notional[3])
Owed == Remaining(2) * Debit(Mark[2]) + Remaining(3) * Debit(Mark[3])

NoOverdraft == balance >= Owed /\ balance >= 0 /\ savedCash >= 0
NoOversell == filled[1] + Remaining(1) <= Initial[1] /\ holdings[1] >= 0
FeesIncluded == Committed = Debit(plan[2] * Mark[2] + plan[3] * Mark[3])
NoAssumedProceeds ==
    /\ Committed <= account.cash /\ Committed <= account.power
    /\ Spent + Owed <= Committed
WithinCaps ==
    /\ Existing + plan[2] * Mark[2] + plan[3] * Mark[3] <= account.gross
    /\ \A i \in Buys :
         /\ plan[i] * Mark[i] <= NameCap
         /\ notional[i] + Remaining(i) * Mark[i] <= plan[i] * Mark[i]
NoDoubleApplication ==
    /\ balance = account.cash + Credit(notional[1]) - Spent
    /\ \A i \in Orders : holdings[i] = Initial[i] + Side(i) * applied[i]
    /\ IF settled THEN pending = {} /\ applied = filled /\ savedCash = balance
                  ELSE applied = <<0,0,0>> /\ savedCash = account.cash
==============================================================================

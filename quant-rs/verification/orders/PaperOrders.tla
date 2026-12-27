---------------------------- MODULE PaperOrders ----------------------------
EXTENDS Naturals

\* Two ordered sessions. Each batch plans one two-unit buy per symbol.
\* A key denotes a logical session intent, independent of random client IDs.
Sessions == 1..2
Symbols == 1..2
Keys == Sessions \X Symbols
Terminal == {"rejected", "cancelledPartial", "filled"}
Qty(r) == CASE r = "filled" -> 2
            [] r \in {"partial", "cancelledPartial"} -> 1
            [] OTHER -> 0

VARIABLES claim, status, applied, book, remote, posts, pc, slot, observation
durable == <<claim, status, applied, book>>
current == <<claim, slot>>
Active(k) == status[k] \in {"pending", "submitted"}

Init ==
    /\ claim = 0
    /\ status = [k \in Keys |-> "absent"]
    /\ applied = [k \in Keys |-> 0]
    /\ book = [a \in Symbols |-> 0]
    /\ remote = [k \in Keys |-> "missing"]
    /\ posts = [k \in Keys |-> 0]
    /\ pc = "idle" /\ slot = 1 /\ observation = "none"

\* A single runner holds the ledger lock. Any crash, read error, or lost
\* acknowledgement abandons the volatile cursor, never the durable intent.
Abort ==
    /\ pc # "idle"
    /\ pc' = "idle" /\ slot' = 1 /\ observation' = "none"
    /\ UNCHANGED <<durable, remote, posts>>

Reported == {k \in Keys : remote[k] # "missing"}
HasPair == \E i,j \in Reported : i # j
ReportId(k) == IF observation = "collision" THEN <<0, 0>> ELSE k
UniqueIds == \A i,j \in Reported : i # j => ReportId(i) # ReportId(j)

Inspect ==
    /\ pc = "idle"
    /\ observation' \in ({"ok", "badIdentity", "badPosition", "unavailable"}
                         \cup (IF HasPair THEN {"collision"} ELSE {}))
    /\ pc' = "checking"
    /\ UNCHANGED <<durable, remote, posts, slot>>

Delta(k) == IF Active(k) THEN Qty(remote[k]) - applied[k] ELSE 0
Expected(a) == book[a] + Delta(<<1,a>>) + Delta(<<2,a>>)
BrokerPosition(a) == Qty(remote[1,a]) + Qty(remote[2,a])
                     + (IF observation = "badPosition" /\ a = 1 THEN 1 ELSE 0)

\* confirm_intents and save_book. An active intent without a terminal broker
\* report stays unresolved, including a crash just before transmission.
Reconcile ==
    /\ pc = "checking"
    /\ observation \notin {"unavailable", "badIdentity"}
    /\ UniqueIds
    /\ \A k \in Keys : Active(k) => remote[k] \in Terminal
    /\ \A a \in Symbols : Expected(a) = BrokerPosition(a)
    /\ status' = [k \in Keys |-> IF Active(k) THEN "settled" ELSE status[k]]
    /\ applied' = [k \in Keys |-> applied[k] + Delta(k)]
    /\ book' = [a \in Symbols |-> Expected(a)]
    /\ pc' = "ready"
    /\ UNCHANGED <<claim, remote, posts, slot, observation>>

\* A successful plan and risk check reach the strictly increasing SQLite claim.
Claim(day) ==
    /\ pc = "ready" /\ day > claim
    /\ claim' = day /\ pc' = "batch" /\ observation' = "none"
    /\ UNCHANGED <<status, applied, book, remote, posts, slot>>

Persist ==
    /\ pc = "batch"
    /\ status' = [status EXCEPT ![current] = "pending"]
    /\ pc' = "send"
    /\ UNCHANGED <<claim, applied, book, remote, posts, slot, observation>>

\* Count every outbound attempt, even if it never reaches the broker.
Post(delivered) ==
    /\ pc = "send"
    /\ posts' = [posts EXCEPT ![current] = @ + 1]
    /\ remote' = [remote EXCEPT ![current] = IF delivered THEN "open" ELSE "missing"]
    /\ pc' = "posted"
    /\ UNCHANGED <<durable, slot, observation>>

\* An acknowledged order may still be open while this batch submits its
\* next prevalidated order. A new batch must first reconcile all of them.
RecordAck ==
    /\ pc = "posted" /\ remote[current] # "missing"
    /\ status' = [status EXCEPT ![current] = "submitted"]
    /\ pc' = IF slot = 1 THEN "batch" ELSE "idle"
    /\ slot' = IF slot = 1 THEN 2 ELSE 1
    /\ UNCHANGED <<claim, applied, book, remote, posts, observation>>

BrokerStep(k) ==
    /\ remote[k] \in {"open", "partial"}
    /\ \E r \in (IF remote[k] = "open" THEN {"partial", "rejected", "filled"}
                                      ELSE {"cancelledPartial", "filled"}) :
          remote' = [remote EXCEPT ![k] = r]
    /\ UNCHANGED <<durable, posts, pc, slot, observation>>

Next == Abort \/ Inspect \/ Reconcile \/ Persist \/ RecordAck
        \/ (\E d \in Sessions : Claim(d))
        \/ Post(TRUE) \/ Post(FALSE)
        \/ (\E k \in Keys : BrokerStep(k))

AtMostOnePost == \A k \in Keys : posts[k] <= 1

DurableBeforePost ==
    /\ (pc = "send" => claim \in Sessions /\ status[current] = "pending")
    /\ \A k \in Keys : posts[k] > 0 => (k[1] <= claim /\ status[k] # "absent")

DistinctRemoteOrders == pc = "ready" => UniqueIds

NoTradingWhileUnresolved ==
    /\ (pc = "ready" => observation = "ok" /\ (\A k \in Keys : ~Active(k)))
    /\ (pc \in {"batch", "send"} =>
          \A k \in Keys : (Active(k) /\ k # current) =>
             (k[1] = claim /\ k[2] < slot /\ status[k] = "submitted"))

NoDoubleCount ==
    /\ \A k \in Keys :
         IF status[k] = "settled"
         THEN remote[k] \in Terminal /\ applied[k] = Qty(remote[k])
         ELSE applied[k] = 0
    /\ \A a \in Symbols : book[a] = applied[1,a] + applied[2,a]
=============================================================================

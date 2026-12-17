"""Greedy fixed or scripted CEE routes on one device, without policy or billing."""

import torch

# In proposal order: the last role always proposes to Target.
_ROLES = {
    "full": ("little", "draft"),
    "end_cloud": ("little",),
    "edge_cloud": ("draft",),
}


def _verify(decoder, proposal, proposer, verifier):
    verifier.forward_context(proposal.tokens)
    decision = decoder._cee_verify_proposal(
        proposal,
        proposer,
        verifier,
        wire_probabilities=proposal.probabilities,
        output_device=proposal.tokens.device,
    )
    accepted = proposal.tokens[:, : decision.accepted_end + 1]
    return decision, torch.cat((accepted, decision.token), dim=1)


@torch.no_grad()
def decode_route(decoder, prefix, caches, route, *, window=5, on_first=None):
    """Decode one prompt with fresh caches. Only committed reflects EOS and cap."""
    output, rounds = decode_plan(
        decoder, prefix, caches, (route,), window=window, on_first=on_first
    )
    for row in rounds:
        del row["route"], row["catchup"]
    return output, rounds


@torch.no_grad()
def decode_plan(
    decoder, prefix, caches, plan, *, window=5, on_first=None, on_sync=None
):
    """Use one route per Target round, holding the final route until termination.

    Start with fresh, independent caches. A returning model must see the entire
    committed prefix before the new proposal. Only its missing suffix costs work.
    """
    if not isinstance(plan, tuple) or not plan:
        raise ValueError("Expected a nonempty tuple of CEE routes")
    used = {"target"}
    for route in plan:
        if not isinstance(route, str) or route not in _ROLES:
            raise ValueError(f"Unknown CEE route: {route}")
        used.update(_ROLES[route])
    if decoder.args.temp != 0 or window <= 0:
        raise ValueError("Fixed routes require greedy decoding and a positive window")
    if prefix.ndim != 2 or prefix.shape[0] != 1 or prefix.shape[1] == 0:
        raise ValueError("Expected a single nonempty prompt")

    target = caches["target"]
    device = target.device
    if len({id(caches[r]) for r in used}) != len(used) or any(
        caches[r].current_length or caches[r].device != device for r in used
    ):
        raise ValueError("Expected fresh, independent caches on one device")
    previous = ()
    prefix = prefix.to(device=device, dtype=torch.long)
    limit = prefix.shape[1] + decoder.args.max_tokens
    top_k = decoder.args.transfer_top_k
    rounds = []
    while prefix.shape[1] < limit:
        start = prefix.shape[1]
        route = plan[min(len(rounds), len(plan) - 1)]
        roles = _ROLES[route]
        catchup = {}
        for role in roles:
            if not previous or role in previous:
                continue
            cache = caches[role]
            missing = start - cache.current_length
            if missing == 0:
                continue
            if on_sync is not None:
                on_sync(role, "start")
            cache.forward_context(prefix)
            if on_sync is not None:
                on_sync(role, "end")
            catchup[role] = missing
        previous = roles
        proposer = caches[roles[-1]]
        inner = inner_accepted = 0
        if route == "full":
            little = caches["little"]
            small = decoder._cee_propose(little, prefix, window, top_k)
            first, carried = _verify(decoder, small, little, proposer)
            inner, inner_accepted = small.count, first.accepted_count
            # Even an inner EOS is only a candidate until Target verifies it.
            draft = decoder._cee_propose(proposer, carried, window, top_k)
            proposal = decoder._cee_target_proposal(first, draft, start)
        else:
            proposal = decoder._cee_propose(proposer, prefix, window, top_k)

        final, output = _verify(decoder, proposal, proposer, target)
        prefix, eos = decoder._stop_at_eos(output[:, :limit], start)
        # Never retain a rejected Little suffix or pretend a bonus was fed back.
        # Target's last retained logits row predicts the final committed token.
        end = prefix.shape[1] - 1
        for role in (*roles, "target"):
            cache = caches[role]
            if cache.current_length > end:
                cache.rollback(end)
        rounds.append(
            dict(
                inner=inner,
                inner_accepted=inner_accepted,
                outer=proposal.count,
                outer_accepted=final.accepted_count,
                committed=prefix.shape[1] - start,
                route=route,
                catchup=catchup,
            )
        )
        if len(rounds) == 1 and on_first is not None:
            on_first()
        if eos:
            break
    return prefix, rounds

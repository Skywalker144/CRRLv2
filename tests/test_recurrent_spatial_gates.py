"""Replay and live stepping must agree even with hidden input perturbations."""
import torch
import numpy as np
from crrlv2.env.engine import vector
from crrlv2.models import registry
from crrlv2.models.recurrent_state import gather_rows, scatter_rows, reset_rows, action_echo
from crrlv2.models.symmetry import mirror_public, mirror_tiles, even_hands


def test_public_history_reset_and_reflection():
    with vector(2) as env:
        env.reset()
        z=np.zeros(2,np.int32)
        for _ in range(26):
            env.step_v4(z,z,z,z)
        u=torch.from_numpy(env.pack_v4().packed.copy().view(np.int32)).cuda()
    model=registry.build("rs_3m_gru").cuda()
    state=model.initial_state(len(u),u.device)
    reset=torch.zeros(len(u),3,dtype=torch.bool,device=u.device)
    reset[:,0]=True
    reset[1,2]=True
    prev=action_echo(u,u.new_zeros(len(u),2))[:,None].repeat(1,3,1)
    assert prev[...,6].all() and not state['echo'].any()
    prev[:,0]=0
    with torch.no_grad():
        model.p['gru/planner'].normal_(std=.02)
        model.p['echo/decision'].normal_(std=.02)
        x=u[:,None].expand(-1,3,-1)
        out,end=model(x,state,prev,reset)
        mirrored=mirror_public(u)
        assert torch.equal(mirror_public(mirrored),u)
        other,_=model(mirrored[:,None].expand_as(x),state,prev,reset)
        assert torch.equal(out.action_logits,other.action_logits)
        assert torch.equal(out.tile_logits[:,2],mirror_tiles(other.tile_logits[:,2],even_hands(u)))
        poisoned=x.clone()
        for a,b in ((15,23),(24,40),(88,104)):
            poisoned[...,a:b]=13579
            poisoned[...,384+a*32:384+b*32]=53123
        poisoned[...,240:336]=31
        poisoned[...,342:366]=71
        poisoned[...,3200:]=53123
        safe,st=model(poisoned,state,prev,reset)
        assert torch.equal(out.action_logits,safe.action_logits) and torch.equal(out.tile_logits,safe.tile_logits)
        assert all(torch.equal(v,st[k]) for k,v in end.items())
        changed=prev.clone()
        changed[:,2]=0
        y,_=model(x,state,changed,reset)
        assert torch.equal(y.action_logits[:,:2],out.action_logits[:,:2])
        assert torch.equal(y.action_logits[1],out.action_logits[1])
        rows=u.new_tensor([2,0],dtype=torch.long)
        copy=scatter_rows(state,rows,gather_rows(end,rows))
        clear=reset_rows(copy,torch.arange(len(u),device=u.device)==2)
        for k,v in end.items():
            assert torch.equal(v[0],clear[k][0]) and not clear[k][2].any()

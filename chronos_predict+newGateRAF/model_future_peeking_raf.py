import torch
import torch.nn as nn
from typing import Optional
from chronos.chronos_bolt import ChronosBoltModelForForecasting, ChronosBoltOutput


class ChronosBoltFiDModel(ChronosBoltModelForForecasting):
    def __init__(self, config):
        super().__init__(config)
        d_model = config.d_model

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=8,
            batch_first=True,
        )
        self.cross_attn_norm = nn.LayerNorm(d_model)

    def encode_prenormalized(self, context: torch.Tensor, mask: torch.Tensor = None):
        batch_size, _ = context.shape
        mask = mask.to(context.dtype) if mask is not None else (~torch.isnan(context)).to(context.dtype)
        context = context.to(self.dtype)
        mask = mask.to(self.dtype)

        patched_context = self.patch(context)
        patched_mask = torch.nan_to_num(self.patch(mask), nan=0.0)
        patched_context = torch.where(patched_mask > 0.0, patched_context, 0.0)
        patched_context = torch.cat([patched_context, patched_mask], dim=-1)

        attention_mask = patched_mask.sum(dim=-1) > 0
        input_embeds = self.input_patch_embedding(patched_context)

        encoder_outputs = self.encoder(attention_mask=attention_mask, inputs_embeds=input_embeds)
        return encoder_outputs[0], attention_mask

    def forward(
        self,
        context: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        target: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        raf_context: Optional[torch.Tensor] = None,
        raf_mask: Optional[torch.Tensor] = None,
        raf_future: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> ChronosBoltOutput:
        batch_size = context.size(0)
        pred_len = self.chronos_config.prediction_length
        quantile_preds_shape = (batch_size, self.num_quantiles, pred_len)

        base_mask = mask if mask is not None else torch.ones_like(context, dtype=torch.bool)

        local_hidden, loc_scale_raw, input_embeds, attention_mask = self.encode(
            context=context, mask=base_mask
        )
        loc, scale = loc_scale_raw
        loc_scale = (loc, scale)

        combined_hidden = local_hidden
        combined_attn = attention_mask

        if raf_context is not None and raf_context.dim() == 3:
            K = raf_context.size(1)
            L_ret = raf_context.size(2)
            raf_ctx_folded = raf_context.view(batch_size * K, L_ret)
            raf_mask_folded = (
                raf_mask.view(batch_size * K, L_ret) if raf_mask is not None else None
            )
            raf_hidden_folded, raf_attn_folded = self.encode_prenormalized(
                raf_ctx_folded, raf_mask_folded
            )
            L_ret_patches = raf_hidden_folded.size(1)
            D = raf_hidden_folded.size(2)
            raf_seq_hidden = raf_hidden_folded.view(batch_size, K, L_ret_patches, D)
            raf_attn = raf_attn_folded.view(batch_size, K, L_ret_patches)

            raf_seq_cat = raf_seq_hidden.view(batch_size, K * L_ret_patches, D)
            raf_attn_cat = raf_attn.view(batch_size, K * L_ret_patches)
            combined_hidden = torch.cat([raf_seq_cat, local_hidden], dim=1)
            combined_attn = torch.cat([
                raf_attn_cat.to(attention_mask.dtype), attention_mask
            ], dim=1)

        sequence_output = self.decode(input_embeds, combined_attn, combined_hidden)

        if raf_future is not None:
            raf_future_norm = (raf_future - loc.unsqueeze(1)) / scale.unsqueeze(1)
            B_f, K_f, P_f = raf_future_norm.shape

            raf_fut_folded = raf_future_norm.view(B_f * K_f, P_f).to(self.dtype)
            raf_fut_hidden_folded, _ = self.encode_prenormalized(raf_fut_folded)
            L_fut_patches = raf_fut_hidden_folded.size(1)
            D_fut = raf_fut_hidden_folded.size(2)

            kv = raf_fut_hidden_folded.view(B_f, K_f * L_fut_patches, D_fut)
            q = sequence_output.to(self.dtype)

            attn_out, _ = self.cross_attn(query=q, key=kv, value=kv)
            sequence_output = self.cross_attn_norm(q + attn_out)

        quantile_preds = self.output_patch_embedding(sequence_output).view(*quantile_preds_shape)

        loss = None
        if target is not None:
            target_norm, _ = self.instance_norm(target, loc_scale)
            target_norm = target_norm.unsqueeze(1).to(quantile_preds.device)
            target_mask_t = (
                target_mask.unsqueeze(1).to(quantile_preds.device)
                if target_mask is not None
                else torch.ones_like(target_norm, dtype=torch.bool)
            )
            target_norm = target_norm.masked_fill(~target_mask_t, 0.0)

            loss = (
                2 * torch.abs(
                    (target_norm - quantile_preds)
                    * ((target_norm <= quantile_preds).float() - self.quantiles.view(1, self.num_quantiles, 1).to(quantile_preds.device))
                )
                * target_mask_t.float()
            )
            loss = loss.mean(dim=-2).mean(dim=-1).mean()

        quantile_preds = self.instance_norm.inverse(
            quantile_preds.view(batch_size, -1), loc_scale
        ).view(*quantile_preds_shape)

        return ChronosBoltOutput(loss=loss, quantile_preds=quantile_preds)

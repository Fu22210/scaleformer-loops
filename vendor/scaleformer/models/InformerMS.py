# Copyright (c) 2019-present, Royal Bank of Canada.
# Copyright (c) 2021 THUML @ Tsinghua University
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#####################################################################################
# Code is based on the Autoformer (https://arxiv.org/pdf/2106.13008.pdf) implementation
# from https://github.com/thuml/Autoformer by THUML @ Tsinghua University
####################################################################################

"""Scaleformer with controlled changes to parameter sharing, feedback and depth."""

import copy
import os

import torch
import torch.nn as nn
from layers.Embed import DataEmbedding_mine
from layers.SelfAttention_Family import AttentionLayer, ProbAttention
from layers.Transformer_EncDec import (
    ConvLayer,
    Decoder,
    DecoderLayer,
    Encoder,
    EncoderLayer,
)


def pool(x, scale):
    """Average adjacent time steps in a [batch, time, channels] tensor."""
    if x is None:
        return None
    return nn.functional.avg_pool1d(x.transpose(1, 2), scale, scale).transpose(1, 2)


def resize(x, factor=2):
    """Interpolate along time, with identical half-pixel alignment at every pass."""
    return nn.functional.interpolate(
        x.transpose(1, 2), scale_factor=factor, mode="linear", align_corners=False
    ).transpose(1, 2)


class ForecastBlock(nn.Module):
    """One encoder, one decoder and their scale-aware embeddings."""

    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention

        self.prob_forecasting = configs.prob_forecasting
        c_out = configs.c_out * 2 if self.prob_forecasting else configs.c_out

        self.enc_embedding = DataEmbedding_mine(
            configs.enc_in, configs.d_model, configs.embed, configs.freq, configs.dropout
        )
        self.dec_embedding = DataEmbedding_mine(
            configs.dec_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
            is_decoder=True,
        )

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        ProbAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=configs.output_attention,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for l in range(configs.e_layers)
            ],
            [ConvLayer(configs.d_model) for l in range(configs.e_layers - 1)]
            if configs.distil
            else None,
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        ProbAttention(
                            True,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    AttentionLayer(
                        ProbAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for l in range(configs.d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
            projection=nn.Linear(configs.d_model, c_out, bias=True),
        )

    def forecast(
        self,
        history,
        draft,
        history_time,
        future_time,
        scale,
        first_scale,
        label_len,
        self_mask,
        cross_mask,
    ):
        """Center history and draft together. The known decoder prefix counts only once."""
        future = draft[:, label_len // scale :]
        center = torch.cat((history, future), dim=1).mean(1, keepdim=True)
        args = dict(scale=scale, first_scale=first_scale, label_len=label_len)
        positions = slice(scale // 2, None, scale)
        memory = self.enc_embedding(history - center, history_time[:, positions], **args)
        memory, _ = self.encoder(memory)
        query = self.dec_embedding(draft - center, future_time[:, positions], **args)
        output = self.decoder(
            query, memory, x_mask=pool(self_mask, scale), cross_mask=pool(cross_mask, scale)
        )
        if self.prob_forecasting:
            location, spread = output.chunk(2, dim=-1)
            return location + center, nn.functional.softplus(spread)
        return output + center, None


class Model(ForecastBlock):
    """Refine the same horizon at several resolutions, coarse to fine.

    The first block lives on this object to preserve the original checkpoint keys.
    Independent copies start at exactly the same weights and have separate gradients.
    """

    def __init__(self, configs):
        super().__init__(configs)
        self.scales = configs.scales
        self.scale_factor = configs.scale_factor
        variant = os.getenv("SF_VARIANT", "official")
        if variant not in ("official", "untied", "reset", "untied_reset"):
            raise ValueError(f"Unknown variant {variant}")
        self.reset = variant in ("reset", "untied_reset")
        self.untied = variant in ("untied", "untied_reset")
        if self.untied:
            # Clone before registering the replicas, so no child holds a copy of the others.
            self.replicas = nn.ModuleList(copy.deepcopy(self) for _ in self.scales[1:])

    def make_draft(self, decoder_input, previous, label_len, scale):
        """The known prefix comes from observations. Only future positions get feedback."""
        if previous is None or self.reset:
            return pool(decoder_input, scale)
        # Interpolate the complete decoder output first, as in Algorithm 1's implementation.
        # Detach between passes. Each pass still receives its own training loss.
        draft = resize(previous.detach(), self.scale_factor)
        draft[:, : label_len // scale] = pool(decoder_input[:, :label_len], scale)
        return draft

    def forward(
        self,
        x_enc,
        x_mark_enc,
        x_dec,
        x_mark_dec,
        enc_self_mask=None,
        dec_self_mask=None,
        dec_enc_mask=None,
        exit_threshold=None,
    ):
        """Return all predictions, or the gated full-resolution prediction, mask and score."""
        label_len = x_dec.size(1) - self.pred_len
        outputs = []
        previous = None
        gated = exit_threshold is not None
        if gated and (self.training or self.prob_forecasting or self.scales[-3:] != [4, 2, 1]):
            raise ValueError("Early exit requires point forecasts in eval mode ending in 4, 2, 1.")

        for i, scale in enumerate(self.scales):
            if gated and scale == 1:
                # The last block sees only windows whose forecasts still change substantially.
                change = outputs[-1] - resize(outputs[-2])
                score = change.square().mean((1, 2)).sqrt()
                refine = score > exit_threshold
                prediction = resize(outputs[-1])
                if not refine.any():
                    return prediction, refine, score
                x_enc, x_mark_enc = x_enc[refine], x_mark_enc[refine]
                x_dec, x_mark_dec = x_dec[refine], x_mark_dec[refine]
                previous = previous[refine]

            block = self.replicas[i - 1] if self.untied and i else self
            history = pool(x_enc, scale)
            draft = self.make_draft(x_dec, previous, label_len, scale)
            previous, spread = block.forecast(
                history,
                draft,
                x_mark_enc,
                x_mark_dec,
                scale,
                self.scales[0],
                label_len,
                dec_self_mask,
                dec_enc_mask,
            )
            result = previous if spread is None else torch.cat((previous, spread), dim=2)
            outputs.append(result[:, -(self.pred_len // scale) :])

        if gated:
            prediction[refine] = outputs[-1]
            return prediction, refine, score
        return outputs

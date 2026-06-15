#!/usr/bin/env python3
"""Recipe for training a whisper-based ASR system with librispeech.
The system employs whisper from OpenAI (https://cdn.openai.com/papers/whisper.pdf).
This recipe take the whisper encoder-decoder to fine-tune on the NLL.

If you want to only use the whisper encoder system, please refer to the recipe
speechbrain/recipes/LibriSpeech/ASR/CTC/train_with_whisper.py

To run this recipe, do the following:
> python train_with_whisper.py hparams/train_hf_whisper.yaml

To add adapters and train only a fraction of the parameters, do:
> python train_with_whisper.py hparams/train_whisper_lora.yaml

Authors
 * Peter Plantinga 2024
 * Adel Moumen 2022, 2024
 * Titouan Parcollet 2022
"""

import os

import sys
from pathlib import Path

import torch
from hyperpyyaml import load_hyperpyyaml

import speechbrain as sb
from speechbrain.utils.data_utils import undo_padding
from speechbrain.utils.distributed import if_main_process, run_on_main
from speechbrain.utils.logger import get_logger

import re
from mix_process import swap_before_after_special_token, convert_texts_to_word_lists, mix_audio_fixed_delay, de1_st2
from speed_process import speed_perturb


logger = get_logger(__name__)


# Define training procedure
class ASR(sb.Brain):
    def compute_forward(self, batch, stage):
        """Forward computations from the waveform batches to the output probabilities."""
        batch = batch.to(self.device)
        wavs, wav_lens = batch.sig
        bos_tokens, bos_tokens_lens = batch.tokens_bos
        wavs_o = wavs

            
        
        
        # Add waveform augmentation if specified.
        if stage == sb.Stage.TRAIN and hasattr(self.hparams, "wav_augment"):
            wavs, wav_lens = self.hparams.wav_augment(wavs, wav_lens)
            bos_tokens = self.hparams.wav_augment.replicate_labels(bos_tokens)
            bos_tokens_lens = self.hparams.wav_augment.replicate_labels(bos_tokens_lens)
        
        # We compute the padding mask and replace the values with the pad_token_id
        # that the Whisper decoder expect to see.
        abs_tokens_lens = torch.round(
            bos_tokens_lens * bos_tokens.shape[1]
        ).long()
        pad_mask = (
            torch.arange(abs_tokens_lens.max(), device=self.device)[None, :]
            < abs_tokens_lens[:, None]
        )
        bos_tokens[~pad_mask] = self.tokenizer.pad_token_id

       
        hyps_fast = False
        if stage == sb.Stage.TEST:
            if (33*16000) >= wavs.shape[1] > (30*16000):
                wavs = speed_perturb(wavs, 90)
            elif (35*16000) >= wavs.shape[1] > (33*16000):
                wavs = speed_perturb(wavs, 85)
            elif (40*16000) >= wavs.shape[1] > (35*16000):
                wavs = speed_perturb(wavs, 80)
            elif wavs.shape[1] > (40*16000):
                wavs = speed_perturb(wavs, 75)
            else:
                hyps_fast = True
                



        # Forward encoder + decoder
        enc_out, logits, _ = self.modules.whisper(wavs, bos_tokens)
        log_probs = self.hparams.log_softmax(logits)
        
        hyps = None
        if stage == sb.Stage.VALID:
            hyps, _, _, _ = self.hparams.valid_search(enc_out.detach(), wav_lens)
        elif stage == sb.Stage.TEST: # <|cc|> : 51865              
            hyps, _, _, _ = self.hparams.test_search(enc_out.detach(), wav_lens)
    
            h = 32
            if wavs.shape[1] > (h * 16000):
                enc_out, logits, _ = self.modules.whisper(wavs[:, (30 * 16000):], bos_tokens)
                hyps2, _, _, _ = self.hparams.test_search(enc_out.detach(), wav_lens)
                for i in range(len(wav_lens)):    
                    if (wav_lens[i] * wavs.shape[1]).item() > (h * 16000):     
                        hyps[i] = hyps[i] + [220] + hyps2[i]
                
            if  hyps_fast != False:
                # Decode token terms to words
                predicted_words = [
                    self.tokenizer.decode(t, skip_special_tokens=False).strip()
                    for t in hyps
                ]
                predicted_words = convert_texts_to_word_lists(predicted_words)
                predicted_words[0] = de1_st2(predicted_words[0])
                _, error, _, _ = swap_before_after_special_token(predicted_words[0])
                # cc = ("<|cc|>" not in predicted_words[0])
                # if error == True or cc:
                if error == True:
                    sig_fast = speed_perturb(wavs_o, 90)
                    enc_out_fast, logits_fast, _ = self.modules.whisper(sig_fast, bos_tokens)
                    hyps, _, _, _ = self.hparams.test_search(enc_out_fast.detach(), wav_lens)  
  
        return log_probs, hyps, wav_lens

    def compute_objectives(self, predictions, batch, stage):
        """Computes the loss NLL given predictions and targets."""

        (log_probs, hyps, wav_lens) = predictions
        batch = batch.to(self.device)
        ids = batch.id
        tokens_eos, tokens_eos_lens = batch.tokens_eos

        # Label Augmentation
        if stage == sb.Stage.TRAIN and hasattr(self.hparams, "wav_augment"):
            tokens_eos = self.hparams.wav_augment.replicate_labels(tokens_eos)
            tokens_eos_lens = self.hparams.wav_augment.replicate_labels(
                tokens_eos_lens
            )

        loss = self.hparams.nll_loss(
            log_probs, tokens_eos, length=tokens_eos_lens
        )

        if stage != sb.Stage.TRAIN:
            tokens, tokens_lens = batch.tokens

            # Decode token terms to words
            predicted_words = [
                self.tokenizer.decode(t, skip_special_tokens=False).strip()
                for t in hyps
            ]

            # Convert indices to words
            target_words = undo_padding(tokens, tokens_lens)
            target_words = self.tokenizer.batch_decode(
                target_words, skip_special_tokens=False
            )
            
            predicted_words = convert_texts_to_word_lists(predicted_words) #新增
            target_words = convert_texts_to_word_lists(target_words)  #新增
            
            
            
                
            # if hasattr(self.hparams, "normalized_transcripts"):
            #     if hasattr(self.tokenizer, "normalize"):
            #         normalized_fn = self.tokenizer.normalize
            #     else:
            #         normalized_fn = self.tokenizer._normalize
            #     predicted_words = [normalized_fn(text).split(" ") for text in predicted_words]
            #     target_words = [normalized_fn(text).split(" ") for text in target_words]
            #     print(target_words)
            # else:
            #     predicted_words = [text.split(" ") for text in predicted_words]
            #     target_words = [text.split(" ") for text in target_words]
        
            
            
            
            for i in range(len(predicted_words)):  #逐筆資料測試交換的wer是否比較好
                predicted_words[i] = de1_st2(predicted_words[i])
                                
                sample_wer = self.hparams.error_rate_computer()
                sample_wer.append([ids[i]], [predicted_words[i]], [target_words[i]])
                original_wer = sample_wer.summarize('error_rate')
                sample_wer2 = self.hparams.error_rate_computer()
                target_swapped, _, _, _ = swap_before_after_special_token(target_words[i])
                sample_wer2.append([ids[i]], [predicted_words[i]], [target_swapped])
                swapped_wer = sample_wer2.summarize('error_rate')
           

                if original_wer > swapped_wer: target_words[i] = target_swapped 
            
            self.wer_metric.append(ids, predicted_words, target_words)
            self.cer_metric.append(ids, predicted_words, target_words)

        return loss

    def on_stage_start(self, stage, epoch):
        """Gets called at the beginning of each epoch"""
        if stage != sb.Stage.TRAIN:
            self.cer_metric = self.hparams.cer_computer()
            self.wer_metric = self.hparams.error_rate_computer()

    def on_stage_end(self, stage, stage_loss, epoch):
        """Gets called at the end of an epoch."""
        # Compute/store important stats
        stage_stats = {"loss": stage_loss}
        if stage == sb.Stage.TRAIN:
            self.train_stats = stage_stats
        else:
            stage_stats["CER"] = self.cer_metric.summarize("error_rate")
            stage_stats["WER"] = self.wer_metric.summarize("error_rate")

        # Perform end-of-iteration things, like annealing, logging, etc.
        if stage == sb.Stage.VALID:
            lr = self.hparams.lr_annealing_whisper.current_lr
            self.hparams.train_logger.log_stats(
                stats_meta={"epoch": epoch, "lr": lr},
                train_stats=self.train_stats,
                valid_stats=stage_stats,
            )
            self.checkpointer.save_and_keep_only(
                meta={"WER": stage_stats["WER"]},
                min_keys=["WER"],
            )
        elif stage == sb.Stage.TEST:
            self.hparams.train_logger.log_stats(
                stats_meta={"Epoch loaded": self.hparams.epoch_counter.current},
                test_stats=stage_stats,
            )
            if if_main_process():
                with open(
                    self.hparams.test_wer_file, "w", encoding="utf-8"
                ) as w:
                    self.wer_metric.write_stats(w)


def dataio_prepare(hparams, tokenizer):
    """This function prepares the datasets to be used in the brain class.
    It also defines the data processing pipeline through user-defined functions.
    """
    data_folder = hparams["data_folder"]

    train_data = sb.dataio.dataset.DynamicItemDataset.from_csv(
        csv_path=hparams["train_csv"],
        replacements={"data_root": data_folder},
    )

    if hparams["sorting"] == "ascending":
        # we sort training data to speed up training and get better results.
        train_data = train_data.filtered_sorted(sort_key="duration")
        # when sorting do not shuffle in dataloader ! otherwise is pointless
        hparams["train_loader_kwargs"]["shuffle"] = False

    elif hparams["sorting"] == "descending":
        train_data = train_data.filtered_sorted(
            sort_key="duration", reverse=True
        )
        # when sorting do not shuffle in dataloader ! otherwise is pointless
        hparams["train_loader_kwargs"]["shuffle"] = False

    elif hparams["sorting"] == "random":
        pass
    
    elif hparams["sorting"] == "shuffle":
        hparams["train_loader_kwargs"]["shuffle"] = True
    
    else:
        raise NotImplementedError(
            "sorting must be random, ascending or descending"
        )

    valid_data = sb.dataio.dataset.DynamicItemDataset.from_csv(
        csv_path=hparams["valid_csv"],
        replacements={"data_root": data_folder},
    )
    valid_data = valid_data.filtered_sorted(sort_key="duration")

    # test is separate
    test_datasets = {}
    for csv_file in hparams["test_csv"]:
        name = Path(csv_file).stem
        test_datasets[name] = sb.dataio.dataset.DynamicItemDataset.from_csv(
            csv_path=csv_file, replacements={"data_root": data_folder}
        )
        test_datasets[name] = test_datasets[name].filtered_sorted(
            sort_key="duration"
        )

    datasets = [train_data, valid_data] + [i for k, i in test_datasets.items()]

    # 2. Define audio pipeline:
    @sb.utils.data_pipeline.takes("id", "delay", "wav")
    @sb.utils.data_pipeline.provides("sig")
    def audio_pipeline(id, delay, wav):
        id_parts = re.split("_", id)
        if len(id_parts) >= 3: 
            wav_parts = re.split("_", wav)
            wav1, wav2 = wav_parts
            sig1 = sb.dataio.dataio.read_audio(wav1)
            sig2 = sb.dataio.dataio.read_audio(wav2)
            delay = float(delay) if delay is not None else 0.
            sig = mix_audio_fixed_delay(sig1, sig2, delay)
        else:
            sig = sb.dataio.dataio.read_audio(wav)
        
        # sig = speed_perturb(sig, 90)
        # if (33*16000) >= sig.shape[0] > (30*16000):
        #     sig = speed_perturb(sig, 90)
        # elif (35*16000) >= sig.shape[0] > (33*16000):
        #     sig = speed_perturb(sig, 85)
        # elif (40*16000) >= sig.shape[0] > (35*16000):
        #     sig = speed_perturb(sig, 80)
        # elif (100*16000) >= sig.shape[0] > (40*16000):
        #     sig = speed_perturb(sig, 75)
   
            
        return sig

    sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline)

    # 3. Define text pipeline:
    @sb.utils.data_pipeline.takes("wrd", "id")
    @sb.utils.data_pipeline.provides(
        "wrd", "tokens_list", "tokens_bos", "tokens_eos", "tokens"
    )
    def text_pipeline(wrd, id):
        
        # if (
        #     "normalized_transcripts" in hparams
        #     and hparams["normalized_transcripts"]
        # ):
        
        # wrd_parts = re.split(r" <\|cc\|> ", wrd)
        # wrd = tokenizer.normalize(wrd_parts[0]) 
        # if len(wrd_parts) > 1: 
        #     wrd2 = tokenizer.normalize(wrd_parts[1])
        #     wrd = wrd + " <|cc|> " + wrd2
    
        yield wrd
        tokens_list = tokenizer.encode(wrd, add_special_tokens=False)
        yield tokens_list
        tokens_list = tokenizer.build_inputs_with_special_tokens(tokens_list)
        tokens_bos = torch.LongTensor(tokens_list[:-1])
        yield tokens_bos
        tokens_eos = torch.LongTensor(tokens_list[1:])
        yield tokens_eos
        tokens = torch.LongTensor(tokens_list)
        yield tokens

    sb.dataio.dataset.add_dynamic_item(datasets, text_pipeline)

    # 4. Set output:
    sb.dataio.dataset.set_output_keys(
        datasets,
        ["id", "sig", "tokens_list", "tokens_bos", "tokens_eos", "tokens"],
    )

    return train_data, valid_data, test_datasets


if __name__ == "__main__":
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    # CLI:
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])

    # create ddp_group with the right communication protocol
    sb.utils.distributed.ddp_init_group(run_opts)

    with open(hparams_file, encoding="utf-8") as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    # Create experiment directory
    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    # Dataset prep (parsing Librispeech)
    from librispeech_prepare import prepare_librispeech  # noqa

    # multi-gpu (ddp) save data preparation
    run_on_main(
        prepare_librispeech,
        kwargs={
            "data_folder": hparams["data_folder"],
            "tr_splits": hparams["train_splits"],
            "dev_splits": hparams["dev_splits"],
            "te_splits": hparams["test_splits"],
            "save_folder": hparams["output_folder"],
            "merge_lst": hparams["train_splits"],
            "merge_name": "train.csv",
            "skip_prep": hparams["skip_prep"],
        },
    )

    # Defining tokenizer and loading it
    tokenizer = hparams["whisper"].tokenizer
    
    #=========================================================================
    special_tokens_dict = {'additional_special_tokens': tokenizer.special_tokens_map['additional_special_tokens'] + ['<|cc|>']}
    tokenizer.add_special_tokens(special_tokens_dict)
    print("Updated Special Tokens:", tokenizer.special_tokens_map)
    whisper_model = hparams["modules"]["whisper"]
    old_embedding = whisper_model.model.decoder.embed_tokens # Extract the embedding layer
    new_embedding = torch.nn.Embedding(len(tokenizer), old_embedding.embedding_dim) # Create new embedding with updated vocabulary size
    new_embedding.weight.data[:old_embedding.weight.size(0)] = old_embedding.weight.data # Copy weights from the old embedding layer
    whisper_model.model.decoder.embed_tokens = new_embedding # Replace the model's embedding layer
    #=========================================================================
    
    # here we create the datasets objects as well as tokenization and encoding
    train_data, valid_data, test_datasets = dataio_prepare(hparams, tokenizer)

    # Trainer initialization
    asr_brain = ASR(
        modules=hparams["modules"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
        opt_class=hparams["whisper_opt_class"],
    )

    # We load the pretrained whisper model
    if "pretrainer" in hparams.keys():
        hparams["pretrainer"].collect_files()
        hparams["pretrainer"].load_collected(asr_brain.device)

    # We dynamically add the tokenizer to our brain class.
    # NB: This tokenizer corresponds to the one used for Whisper.
    asr_brain.tokenizer = tokenizer

    # print("brain.hparams keys:", list(asr_brain.hparams.keys())[:50])
    # print("brain.opt_class:", getattr(asr_brain, "opt_class", None))
    # print("brain.hparams.opt_class:", getattr(asr_brain.hparams, "opt_class", None))
    # print("brain.hparams.optimizer:", getattr(asr_brain.hparams, "optimizer", None))
    # print("brain.hparams.opt_kwargs:", getattr(asr_brain.hparams, "opt_kwargs", None))
    # Training
    asr_brain.fit(
        asr_brain.hparams.epoch_counter,
        train_data,
        valid_data,
        train_loader_kwargs=hparams["train_loader_kwargs"],
        valid_loader_kwargs=hparams["valid_loader_kwargs"],
    )

    # Testing
    os.makedirs(hparams["output_wer_folder"], exist_ok=True)

    for k in test_datasets.keys():  # keys are test_clean, test_other etc
        asr_brain.hparams.test_wer_file = os.path.join(
            hparams["output_wer_folder"], f"wer_{k}.txt"
        )
        asr_brain.evaluate(
            test_datasets[k],
            test_loader_kwargs=hparams["test_loader_kwargs"],
            min_key="WER",
        )
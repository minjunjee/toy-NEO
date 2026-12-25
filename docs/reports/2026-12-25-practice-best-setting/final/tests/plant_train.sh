cd "$(dirname "$0")"; A='loss = loss + outputs["added_loss"] + config.mtp_weight * multiplier * outputs["added_mtp_loss"]'
./plant.sh none-t bank_practice.py '"bank-practice-v3"' '"bank-practice-v3"' t
./plant.sh later_not_faded train.py "$A" 'loss = loss + outputs["added_loss"] + config.mtp_weight * outputs["added_mtp_loss"]' t
./plant.sh later_own_number tinytransformer.py 'BANK_WEIGHT * (means * many / mtp_token_counts.clamp(min=1)).mean()' 'BANK_WEIGHT * means.mean()' t
./plant.sh later_unweighted tinytransformer.py 'BANK_WEIGHT * (means * many / mtp_token_counts.clamp(min=1)).mean()' '(means * many / mtp_token_counts.clamp(min=1)).mean()' t
./plant.sh exits_own_number tinytransformer.py 'targets, theirs, num_output_tokens)' 'targets, theirs, theirs.sum())' t
./plant.sh exits_of_all tinytransformer.py 'targets, counted if early is None else counted & early, num_output_tokens)' 'targets, valid_output, num_output_tokens)' t
./plant.sh counts_not_resumed build.py 'counts(checkpoint if get_checkpoint_mode(args) == "resume" else None)' 'counts(None)' t
./plant.sh shares_turned-t bank_practice.py 'w = FLOOR + 1 - kept[0] / kept[1].clamp(min=1)' 'w = FLOOR + kept[0] / kept[1].clamp(min=1)' t
./plant.sh left_out_added train.py "$A" 'loss = loss + config.mtp_weight * multiplier * outputs["added_mtp_loss"]' t
./plant.sh left_out_later train.py "$A" 'loss = loss + outputs["added_loss"]' t
./plant.sh left_out_codes train.py 'loss = loss + outputs["added_code_loss"]' 'pass' t
./plant.sh codes_unweighted tinytransformer.py 'added_code_loss=BANK_WEIGHT * loss[1]' 'added_code_loss=loss[1]' t
./plant.sh own_token_number tinytransformer.py '(raw_losses * theirs).sum() / num_output_tokens.clamp(min=1)' '(raw_losses * theirs).sum() / theirs.sum().clamp(min=1)' t
./plant.sh right_of_first train.py 'outputs["added_right"][-len(asked):]' 'outputs["added_right"][:len(asked)]' t
./plant.sh log_of_all_pairs train.py 'ours = ~batch["prefix_layout"]["code_once_plan"]["added_pairs"]' 'ours = torch.ones_like(batch["prefix_layout"]["code_once_plan"]["added_pairs"])' t

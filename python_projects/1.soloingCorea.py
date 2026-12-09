import random
import copy
from music21 import *
from music21 import key as m21_key

us = environment.UserSettings()
p = "/home/shaique2384/App Image/MuseScore-Studio-4.7.7.261109195-x86_64.AppImage"
us["musicxmlPath"] = p
us["musescoreDirectPNGPath"] = p
print("musicxmlPath:", us["musicxmlPath"])
print("musescoreDirectPNGPath:", us["musescoreDirectPNGPath"])

# Chord tones but colorful unique intervals
# For ^1 replace 7 with 6, 4 with 2th
# For ^2,^6 replace 3 with 2
# For ^3 replace 4 with 2
# For ^4 replace 3 with 2
# For ^5 replace 3 with 2
# For ^7 replace 4 with 5; b5 for diatonic
# If note difference is b2 P.mid+=12

C2_MIDI = pitch.Pitch("C2").midi  # 36
C4_MIDI = pitch.Pitch("C4").midi  # 60

def clamp_or_reflect_index(idx:int,max_len:int)->int:
  '''
  Reflects out-of-range scale indices back inside [0.max_len-1] like a billiard bounce.
  '''
  if max_len<=1:
    return 0
  while idx<0 or idx>=max_len:
    if idx<0:
      idx=-idx
    if idx>=max_len:
      idx=(2*max_len-1)-idx
  return idx

def pack_chord_c2_c4_no_repeats_no_midi2(
    chord_pitches:list,
    low_midi:int=C2_MIDI,
    high_midi:int=C4_MIDI,
    min_gap_midi:int=2,
)->list:
  '''
  Packs chord voices between C2 (36) and C4 (60):
  1) Removes repeated chord tones (duplicate MIDI notes and duplicate pitchClasses).
  2) When two pitches form a 2nd interval (<= min_gap_midi), expands the voicing across
     two octaves (+12 / -12 semitones) into a 9th instead of keeping a tight 2nd.
  '''
  if not chord_pitches:
    return chord_pitches

  voices=[copy.deepcopy(p) for p in chord_pitches]

  # Fold voices into [C2..C4]
  for v in voices:
    while v.midi < low_midi:
      v.midi += 12
    while v.midi > high_midi:
      v.midi -= 12

  # Remove repeated pitches (exact MIDI and duplicate pitchClass)
  unique_voices=[]
  seen_midis=set()
  seen_pcs=set()
  voices.sort(key=lambda p:p.midi)
  for v in voices:
    if v.midi in seen_midis or v.pitchClass in seen_pcs:
      placed=False
      for candidate_midi in (v.midi + 12, v.midi - 12):
        if low_midi <= candidate_midi <= high_midi:
          test_p=copy.deepcopy(v)
          test_p.midi=candidate_midi
          if test_p.midi not in seen_midis and test_p.pitchClass not in seen_pcs:
            unique_voices.append(test_p)
            seen_midis.add(test_p.midi)
            seen_pcs.add(test_p.pitchClass)
            placed=True
            break
      if not placed:
        continue
    else:
      unique_voices.append(v)
      seen_midis.add(v.midi)
      seen_pcs.add(v.pitchClass)

  unique_voices.sort(key=lambda p:p.midi)

  # Expand 2nd intervals (<= 2 semitones) across two octaves (+12 or -12) within [C2..C4]
  for _ in range(24):
    unique_voices.sort(key=lambda p:p.midi)
    adjusted=False
    for k in range(len(unique_voices)-1):
      if abs(unique_voices[k+1].midi - unique_voices[k].midi) <= min_gap_midi:
        lifted_midi = unique_voices[k+1].midi + 12
        dropped_midi = unique_voices[k].midi - 12
        if lifted_midi <= high_midi and lifted_midi not in seen_midis:
          seen_midis.discard(unique_voices[k+1].midi)
          unique_voices[k+1].midi = lifted_midi
          seen_midis.add(lifted_midi)
          adjusted=True
          break
        elif dropped_midi >= low_midi and dropped_midi not in seen_midis:
          seen_midis.discard(unique_voices[k].midi)
          unique_voices[k].midi = dropped_midi
          seen_midis.add(dropped_midi)
          adjusted=True
          break
    if not adjusted:
      break

  for v in unique_voices:
    while v.midi < low_midi:
      v.midi += 12
    while v.midi > high_midi:
      v.midi -= 12

  unique_voices.sort(key=lambda p:p.midi)
  return unique_voices

def generateConstrainedSteps(nOfSteps:int=32,maxRepeat:int=6,step_weights:list[float] | None=None,bias_toward_center:bool=True):
    '''
    Generates constrained directional steps with run-length limits and weighted interval leaps.
    Returns a list of signed scale-degreesteps (length=nOfSteps-1).
    '''
    if step_weights is None:
      # Favor stepwise motion(1), occasional tertian leaps(2), rare 4rd/6th leaps(4,6) for enclosures
      step_weights=[8.,4.,1.,.1,]
    steps=[]
    current_dir=None
    repeat_count=0
    for i in range(max(0,nOfSteps-1)):
      # Gaussian draw for initial direction; optionally nudge slightly toward 0 near phrase endings
      mean_bias=0.0
      if bias_toward_center and nOfSteps>4:
        progress=i/max(1,nOfSteps-2)
        if progress>0.75:
          mean_bias=-0.25 if random.random()<0.5 else 0.25
      direction=-1 if random.gauss(mean_bias,1.0)<0 else 1
    # Enforce maximum consecutive moves in the same direction
      if direction==current_dir:
        if repeat_count>=maxRepeat:
          direction=-direction
          current_dir=direction
          repeat_count=1
        else:
          repeat_count+=1
      else:
        current_dir=direction
        repeat_count=1
      # Pick leap multiplier: 1=scale step,2=tertianleap,3=quartal leap and 5=leap in 6th
      leap_mult=random.choices([1,2,3,5],weights=step_weights,k=1)[0]
      steps.append(direction*leap_mult)
    return steps
    # also find a way to return current_step for chord creation
    # If beat is 1 melody should be the 5th chord tone else 3rd

def translateChordTonesFromConstrainedSteps(currBarWalkPitch:pitch.Pitch,currScale:scale.Scale=scale.MajorScale('C'),currKeyPitchLimits:list=['C4','B6'],voicing_mode:str=None,)->list:
  '''
    Iteration is outside.
    For quartal voicing add kwargs voicing_mode="quartal"
    for currKeyPitchLimits we can limit root
    '''
  floorPitch=currKeyPitchLimits[0]
  ceilingPitch=currKeyPitchLimits[1]
  # Diatonic scale degrees (0..6 within the key) root selection
  currScale_pitches=currScale.getPitches(floorPitch,ceilingPitch)
  for i,csp in enumerate(currScale_pitches):
    csp.octave-=2
    currScale_pitches[i]=csp
  # Pull a wider pool (2 octaves below floor up to ceiling) so root is 2 scale steps below melody pitch
  low_ref=pitch.Pitch(floorPitch)
  low_ref.octave-=2
  pool=currScale.getPitches(low_ref,ceilingPitch)

  # Locate currBarWalkPitch inside pool so melody note sits on the 3rd (+2 scale steps above root)
  melody_idx=min(range(len(pool)),key=lambda idx:abs(pool[idx].midi-currBarWalkPitch.midi))
  root_idx=max(0,melody_idx-2)
  root_degree=root_idx%7

  if voicing_mode == "quartal":
    # Stack diatonic 4ths (+3 scale steps each) for an open, modern jazz-fusion/score color
    chordTones_idxs = [clamp_or_reflect_index(root_idx + k * 3, len(pool)) for k in range(3)]
    chordTones_pitches=[copy.deepcopy(pool[j]) for j in chordTones_idxs]
  else:
    # Default 4-note voicing: [root (+0), 3rd (+2 -> melody pitchClass), 5th (+4), 7th (+6)]
    chordTones_idxs=[clamp_or_reflect_index(root_idx+k*2,len(pool)) for k in range(4)]
    # All 11 chords except 1 and additionally;
    # For ^1 replace 7 with 6, 4 with 2th
    # For ^2,^6 replace 3 with 2
    # For ^3 replace 4 with 2
    # For ^4 replace 3 with 2
    # For ^5 replace 3 with 2
    # For ^7 replace 4 with 5; b5 for diatonic
    # If note difference is b2 P.mid+=12
    if root_degree==0:
      # ^1: keep 3rd at [1] (melody pitchClass), replace 7th at [3] with 6th (+5), add 2nd (+1)
      chordTones_idxs[2]=clamp_or_reflect_index(root_idx+1,len(pool))
      chordTones_idxs[3]=clamp_or_reflect_index(root_idx+5,len(pool))
    elif root_degree==1 or root_degree==5:
      # ^2, ^6: keep 3rd at [1] (melody pitchClass), color upper voice with 2nd/9th (+1)
      chordTones_idxs[2]=clamp_or_reflect_index(root_idx+1,len(pool))
    elif root_degree==2:
      # ^3: keep 3rd at [1] (melody pitchClass), color with 2nd (+1)
      chordTones_idxs[2]=clamp_or_reflect_index(root_idx+1,len(pool))
    elif root_degree==3 or root_degree==4:
      # ^4, ^5: keep 3rd at [1] (melody pitchClass), color with 2nd (+1)
      chordTones_idxs[2]=clamp_or_reflect_index(root_idx+1,len(pool))
    elif root_degree==6:
      # ^7: keep 3rd at [1] (melody pitchClass), emphasize diatonic b5 (+4)
      chordTones_idxs[2]=clamp_or_reflect_index(root_idx+4,len(pool))

    chordTones_pitches=[copy.deepcopy(pool[j]) for j in chordTones_idxs]
    chordTones_pitches=pack_chord_c2_c4_no_repeats_no_midi2(
      chordTones_pitches,low_midi=C2_MIDI,high_midi=C4_MIDI,min_gap_midi=2
    )
  return chordTones_pitches

def main(num_bars: int = 32, include_chords: bool = True, rest_prob: float = 0.15):
  include_chords = True
  chord_part = stream.Part(id="Harmony")
  chord_part.append(meter.TimeSignature("4/4"))
  chord_part.append(m21_key.Key("C"))
  chord_part.append(clef.BassClef())
  previous_pitches_in_chords=None
  activeScale = scale.MajorScale("C")
  key_str0=activeScale.tonic.name
  score = stream.Score(id="\"soloing Corea\"")
  score.metadata = metadata.Metadata(
        title="\"soloing Corea\"",
        composer="timeFromEpoch",
    )
  melody = stream.Part(id="Melody")
  melody.append(clef.TrebleClef())
  melody.append(meter.TimeSignature("4/4"))
  melody.append(m21_key.Key(f"{key_str0}"))
  # Rhythmic durations in quarter lengths with weights matching 8 : 4 : 1 : 1 feel
  dur_choices = [0.25, 0.5, 1.0, 2.0]
  dur_weights = [8, 4, 1, 1]
  num_bars_per_key=4
  # Start on C5 (index 7 in C4..B6) fr a centered melodic register
  steps_per_bar = 8
  index = 7
  chosen_pitch = pitch.Pitch("C5")
  prev_was_rest = False

  for i in range(num_bars//num_bars_per_key):
    step_cursor = 0
    key_str=activeScale.tonic.name
    melody.append(m21_key.Key(f"{key_str}"))
    # Build pitch pool directly from the active transposed scale so modulations stay consistent
    try:
      dPs = activeScale.getPitches(f"{key_str}4", f"{key_str}6")
    except Exception:
      dPs = activeScale.getPitches("C4", "B6")
    if not dPs:
      dPs = activeScale.getPitches("C4", "B6")
    triadPitchClasses = [dPs[0].pitchClass, dPs[2].pitchClass, dPs[4].pitchClass]  # Root, 3rd, 5th of the active key
    constrainedRandomWalk = generateConstrainedSteps(nOfSteps=num_bars *steps_per_bar + 1,maxRepeat=5,step_weights=[8, 4, 1, 1],)
    # print("Steps:", constrainedRandomWalk)
    for bar_idx in range(num_bars_per_key):
      remaining_ql = 4.0  # One 4/4 measure = 4.0 quarter lengths
      bar_anchor_pitch = None
      while remaining_ql > 1e-6 and step_cursor < len(constrainedRandomWalk):
        # Pick a duration that fits inside the remaining beats of the current 4/4 bar
        valid_pairs = [(d, w) for d, w in zip(dur_choices, dur_weights) if d <= remaining_ql + 1e-6]
        if not valid_pairs:
          ql = round(remaining_ql, 4)
        else:
          v_durs, v_weights = zip(*valid_pairs)
          ql = random.choices(v_durs, weights=v_weights, k=1)[0]

        # Occasional rest using the same duration weights, never two rests in a row
        is_rest = (not prev_was_rest) and (random.random() < rest_prob)
        if is_rest:
          r = note.Rest(duration=duration.Duration(ql))
          melody.append(r)
          remaining_ql -= ql
          prev_was_rest = True
          continue

        step = constrainedRandomWalk[step_cursor]
        step_cursor += 1

        index = clamp_or_reflect_index(index + step, len(dPs))
        chosen_pitch = copy.deepcopy(dPs[index])

        # On the final beat of the last bar, gently snap toward a degree ^1 chord tone if leaping
        if (i * num_bars_per_key + bar_idx) == num_bars - 1 and remaining_ql - ql <= 1e-6:
          while index > 0 and (dPs[index].pitchClass not in triadPitchClasses):
            index -= 1
          chosen_pitch = copy.deepcopy(dPs[index])

        if bar_anchor_pitch is None:
          bar_anchor_pitch = copy.deepcopy(chosen_pitch)

        n = note.Note(chosen_pitch, duration=duration.Duration(ql))
        melody.append(n)
        remaining_ql -= ql
        prev_was_rest = False

      if include_chords:
        pitches_in_chords = translateChordTonesFromConstrainedSteps(
          bar_anchor_pitch or chosen_pitch, activeScale, [f"{key_str}4", f"{key_str}6"]
        )
        if previous_pitches_in_chords is not None:
          # Sort previous and current pitches by MIDI for inversion comparison
          prev_sorted = sorted(previous_pitches_in_chords, key=lambda p: p.midi)
          curr_sorted = sorted(pitches_in_chords, key=lambda p: p.midi)
          n_voices = len(curr_sorted)
          if n_voices > 0:
            min_distance = float('inf')
            best_candidate = curr_sorted
            for inv in range(n_voices):
              candidate = []
              for j in range(n_voices):
                p_copy = copy.deepcopy(curr_sorted[(j + inv) % n_voices])
                if (j + inv) >= n_voices:
                  p_copy.midi += 12
                candidate.append(p_copy)
              candidate.sort(key=lambda p: p.midi)
              cmp_len = min(len(prev_sorted), len(candidate))
              distance = sum(abs(prev_sorted[j].midi - candidate[j].midi) for j in range(cmp_len))
              if distance < min_distance:
                min_distance = distance
                best_candidate = candidate
            pitches_in_chords = best_candidate

        pitches_in_chords = pack_chord_c2_c4_no_repeats_no_midi2(
          pitches_in_chords, low_midi=C2_MIDI, high_midi=C4_MIDI, min_gap_midi=2
        )

        if previous_pitches_in_chords is not None and len(pitches_in_chords) > 0:
          # Limit lowest-note jump from previous lowest note to at most a 4th (5 semitones) using reflection
          prev_low_midi = previous_pitches_in_chords[0].midi
          raw_delta = pitches_in_chords[0].midi - prev_low_midi
          max_leap = 5
          if abs(raw_delta) > max_leap:
            window_span = 2 * max_leap + 1
            reflected_offset = clamp_or_reflect_index(raw_delta + max_leap, window_span) - max_leap
            new_low = prev_low_midi + reflected_offset
            if C2_MIDI <= new_low <= C4_MIDI:
              pitches_in_chords[0].midi = new_low
          pitches_in_chords = pack_chord_c2_c4_no_repeats_no_midi2(
            pitches_in_chords, low_midi=C2_MIDI, high_midi=C4_MIDI, min_gap_midi=2
          )

        previous_pitches_in_chords = copy.deepcopy(pitches_in_chords)
        curr_chord = chord.Chord(pitches_in_chords, quarterLength=4)
        chord_part.append(curr_chord)

    activeScale=activeScale.transpose('m3')
    chord_part.append(m21_key.Key(f"{activeScale.tonic.name}"))

  score.insert(0, melody)
  score.insert(0, chord_part)
  score.show()

if __name__ == "__main__":
  main()
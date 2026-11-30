# NBA Rulebook Grounding: On-Ball Fouls Only

This AI Referee is scoped strictly to **on-ball personal and shooting fouls** governed by **NBA Official Rules — Rule 12, Section I & II**.

---

## 1. Included On-Ball Ruling Classes

### Class `0`: No Foul (`no_foul`)
- **Legal Guarding Position & Verticality**: The defender establishes two feet on the floor facing the ball-handler and jumps vertically within their imaginary cylinder, absorbing contact cleanly on the torso.
- **Clean Block / Hand-on-Ball**: Defender contacts the basketball cleanly before incidental follow-through contact ("high-five" marginal contact or hand as part of the ball).
- **Incidental / Marginal Contact**: Slight brush or "hot-stove" contact that does not affect the ball-handler's speed, quickness, balance, or rhythm (SQBR).

### Class `1`: Defensive On-Ball Foul (`defensive_foul`)
- **Shooting Foul**: Illegal defender contact on the shooter's wrist, forearm, elbow, body cylinder, or landing space during gather, upward shooting motion, or release.
- **On-Ball Blocking / Personal Foul**: Defender fails to establish legal guarding position in the ball-handler's path, slides laterally into the driver's torso/hips, or commits a perimeter reach-in / arm bar / jersey hold on the dribbler.

### Class `2`: Offensive On-Ball Foul (`offensive_foul`)
- **Charging / Player-Control Foul**: Ball-handler drives directly through the torso of a set defender who already established legal guarding position outside the restricted area prior to upward shooting motion.
- **On-Ball Push-Off / Ward-Off**: Dribbler extends their off-arm or shoulder to dislodge a legal on-ball defender and create illegal separation.

---

## 2. Strictly Excluded Plays

Because the camera cropper **follows the basketball**, contact occurring away from the ball is intentionally out of scope and filtered out during dataset curation:
1. **Off-Ball & Away-from-Play Fouls**: Holding cutters, post-up wrestling before an entry pass, or inbound grabs prior to ball release.
2. **Illegal / Moving Screens**: Off-ball screener contact away from the dribbler's direct defender collision.
3. **Loose-Ball & Rebounding Fouls**: Over-the-back or box-out fouls when neither team has player control of the ball.
4. **Non-Foul Officiating Triggers**: Out-of-bounds touch possession reviews, Goaltending / Basket Interference, Traveling, and Technical fouls.

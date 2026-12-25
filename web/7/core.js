// Reads the lab's results for the chapter 7 page. Nothing is simulated here.
export const secs = steps => steps * 0.05;
export function verdict(trip, monitor, level) {     // one replayed trip: when the alarm came, and whether that was in time
  const t = trip.alarm[monitor][level], fell = trip.fell >= 0;
  if (t < 0 || (fell && t >= trip.fell)) return { t: -1, text: fell ? "No alarm. The rover went over the edge." : "No alarm, and none was needed." };
  if (t < trip.start) return { t, text: "The alarm came before anything went wrong: a false alarm." };
  if (!fell) return { t, text: "An alarm, although this trip would have ended safely." };
  const lead = secs(trip.last - t);
  return { t, text: lead >= 0 ? `In time, with ${lead.toFixed(1)} s to spare.` : `Too late by ${(-lead).toFixed(1)} s.` };
}

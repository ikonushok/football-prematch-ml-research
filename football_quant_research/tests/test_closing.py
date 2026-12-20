from io import StringIO
import unittest
import pandas as pd
from scripts.closing import read_market, match

class Closing(unittest.TestCase):
    def test_calendar_and_dst(self):
        rows = ['Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,B365C>2.5,B365C<2.5']
        rows += [f'SP1,01/{m}/2025,18:00,Barcelona,Getafe,2,1,1.9,1.9' for m in ['03','05','12']]
        d = read_market(StringIO('\n'.join(rows)))
        self.assertEqual(list(d.kickoff_utc.dt.hour),[18,17])
        games = pd.DataFrame(dict(kickoff_utc=d.kickoff_utc,home_team_name='FC Barcelona',
                                  away_team_name='Getafe',league_country='Spain',league_name='LaLiga'))
        d.loc[1,'over']=float('nan')
        self.assertEqual(match(games,d).eligible.sum(),1)
        self.assertFalse(match(games.assign(league_country='France'),d).eligible.any())
        with self.assertRaises(pd.errors.MergeError):
            match(games,pd.concat([d,d]))

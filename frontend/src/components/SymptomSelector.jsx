import React, { useState, useEffect } from 'react';
import { Check, ChevronsUpDown, X } from 'lucide-react';
import { Button } from './ui/button';
import { Input } from './ui/input';
import { Label } from './ui/label';
import { Card, CardContent, CardHeader, CardTitle } from './ui/card';
import { Badge } from './ui/badge';
import { Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from './ui/command';
import { Popover, PopoverContent, PopoverTrigger } from './ui/popover';
import { cn } from '../lib/utils';

const SymptomSelector = ({ onSymptomsChange, selectedSymptoms = [] }) => {
  const [availableSymptoms, setAvailableSymptoms] = useState([]);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [searchValue, setSearchValue] = useState('');

  const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;

  // Fetch available symptoms from API
  useEffect(() => {
    const fetchSymptoms = async () => {
      try {
        setLoading(true);
        const response = await fetch(`${BACKEND_URL}/api/symptoms`);
        if (!response.ok) {
          throw new Error('Failed to fetch symptoms');
        }
        const data = await response.json();
        setAvailableSymptoms(data.symptoms || []);
        setError(null);
      } catch (err) {
        setError(err.message);
        console.error('Error fetching symptoms:', err);
      } finally {
        setLoading(false);
      }
    };

    fetchSymptoms();
  }, [BACKEND_URL]);

  // Categorize symptoms by body system
  const categorizeSymptoms = (symptoms) => {
    const categories = {
      'General': ['fever', 'fatigue', 'weight_loss', 'weight_gain', 'dehydration', 'malaise', 'lethargy'],
      'Pain & Discomfort': ['headache', 'chest_pain', 'abdominal_pain', 'back_pain', 'joint_pain', 'muscle_pain', 'neck_pain', 'knee_pain', 'hip_joint_pain'],
      'Respiratory': ['cough', 'breathlessness', 'runny_nose', 'congestion', 'continuous_sneezing', 'throat_irritation', 'phlegm', 'mucoid_sputum', 'rusty_sputum', 'blood_in_sputum'],
      'Digestive': ['nausea', 'vomiting', 'diarrhoea', 'constipation', 'indigestion', 'stomach_pain', 'stomach_bleeding', 'passage_of_gases', 'pain_during_bowel_movements'],
      'Skin & Hair': ['skin_rash', 'itching', 'skin_peeling', 'blister', 'blackheads', 'pus_filled_pimples', 'red_spots_over_body', 'yellow_crust_ooze', 'dischromic _patches'],
      'Neurological': ['dizziness', 'headache', 'loss_of_balance', 'slurred_speech', 'weakness_of_one_body_side', 'spinning_movements', 'unsteadiness', 'visual_disturbances'],
      'Urinary': ['burning_micturition', 'continuous_feel_of_urine', 'dark_urine', 'foul_smell_of urine', 'polyuria', 'spotting_ urination', 'yellow_urine'],
      'Other': []
    };

    const categorized = {};
    const uncategorized = [];

    symptoms.forEach(symptom => {
      let categorized_flag = false;
      for (const [category, keywords] of Object.entries(categories)) {
        if (keywords.some(keyword => symptom.toLowerCase().includes(keyword))) {
          if (!categorized[category]) categorized[category] = [];
          categorized[category].push(symptom);
          categorized_flag = true;
          break;
        }
      }
      if (!categorized_flag) {
        uncategorized.push(symptom);
      }
    });

    if (uncategorized.length > 0) {
      categorized['Other'] = uncategorized;
    }

    return categorized;
  };

  const categorizedSymptoms = categorizeSymptoms(availableSymptoms);

  // Filter symptoms based on search
  const filteredSymptoms = availableSymptoms.filter(symptom =>
    symptom.toLowerCase().includes(searchValue.toLowerCase())
  );

  const handleSymptomSelect = (symptom) => {
    if (!selectedSymptoms.includes(symptom)) {
      const newSymptoms = [...selectedSymptoms, symptom];
      onSymptomsChange(newSymptoms);
    }
    setOpen(false);
    setSearchValue('');
  };

  const handleSymptomRemove = (symptom) => {
    const newSymptoms = selectedSymptoms.filter(s => s !== symptom);
    onSymptomsChange(newSymptoms);
  };

  const clearAllSymptoms = () => {
    onSymptomsChange([]);
  };

  const formatSymptomName = (symptom) => {
    return symptom.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
  };

  if (loading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Select Your Symptoms</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex items-center justify-center p-8">
            <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
            <span className="ml-2">Loading symptoms...</span>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (error) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Select Your Symptoms</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="p-8 text-center text-red-600">
            <p>Error loading symptoms: {error}</p>
            <Button 
              onClick={() => window.location.reload()} 
              variant="outline" 
              className="mt-4"
            >
              Retry
            </Button>
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center justify-between">
          Select Your Symptoms
          {selectedSymptoms.length > 0 && (
            <Button 
              onClick={clearAllSymptoms} 
              variant="outline" 
              size="sm"
              className="text-red-600 hover:text-red-700"
            >
              Clear All
            </Button>
          )}
        </CardTitle>
        <p className="text-sm text-muted-foreground">
          Search and select symptoms you are experiencing. Selected: {selectedSymptoms.length}
        </p>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Symptom Dropdown with Search */}
        <div className="space-y-2">
          <Label htmlFor="symptom-search">Add Symptom</Label>
          <Popover open={open} onOpenChange={setOpen}>
            <PopoverTrigger asChild>
              <Button
                variant="outline"
                role="combobox"
                aria-expanded={open}
                className="w-full justify-between"
              >
                Search symptoms...
                <ChevronsUpDown className="ml-2 h-4 w-4 shrink-0 opacity-50" />
              </Button>
            </PopoverTrigger>
            <PopoverContent className="w-full p-0" align="start">
              <Command>
                <CommandInput 
                  placeholder="Search symptoms..." 
                  value={searchValue}
                  onValueChange={setSearchValue}
                />
                <CommandList>
                  <CommandEmpty>No symptoms found.</CommandEmpty>
                  {Object.entries(categorizedSymptoms).map(([category, symptoms]) => (
                    <CommandGroup key={category} heading={category}>
                      {symptoms
                        .filter(symptom => 
                          symptom.toLowerCase().includes(searchValue.toLowerCase()) &&
                          !selectedSymptoms.includes(symptom)
                        )
                        .map((symptom) => (
                          <CommandItem
                            key={symptom}
                            value={symptom}
                            onSelect={() => handleSymptomSelect(symptom)}
                          >
                            <Check
                              className={cn(
                                "mr-2 h-4 w-4",
                                selectedSymptoms.includes(symptom) ? "opacity-100" : "opacity-0"
                              )}
                            />
                            {formatSymptomName(symptom)}
                          </CommandItem>
                        ))}
                    </CommandGroup>
                  ))}
                </CommandList>
              </Command>
            </PopoverContent>
          </Popover>
        </div>

        {/* Selected Symptoms Display */}
        {selectedSymptoms.length > 0 && (
          <div className="space-y-2">
            <Label>Selected Symptoms ({selectedSymptoms.length})</Label>
            <div className="flex flex-wrap gap-2 p-3 bg-muted/30 rounded-lg min-h-[60px]">
              {selectedSymptoms.map((symptom) => (
                <Badge
                  key={symptom}
                  variant="secondary"
                  className="flex items-center gap-1 px-3 py-1"
                >
                  {formatSymptomName(symptom)}
                  <button
                    onClick={() => handleSymptomRemove(symptom)}
                    className="ml-1 hover:bg-destructive/20 rounded-full p-0.5"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </Badge>
              ))}
            </div>
          </div>
        )}

        {/* Symptom Count Info */}
        <div className="text-xs text-muted-foreground">
          Available symptoms: {availableSymptoms.length} | 
          Categories: {Object.keys(categorizedSymptoms).length}
        </div>
      </CardContent>
    </Card>
  );
};

export default SymptomSelector;